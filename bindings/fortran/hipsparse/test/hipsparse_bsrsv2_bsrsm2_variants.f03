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
! hipsparse BSR triangular solves bsrsv2 and bsrsm2 in every precision
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! L is the 4x4 lower triangular matrix, stored in BSR with 2x2 row-major
! blocks (block row 0: block (0,0), block row 1: blocks (1,0) and (1,1)):
!   L = [ 2 . . . ]
!       [ 1 2 . . ]
!       [ 1 . 2 . ]
!       [ . 1 1 2 ]
! (the fill mode is lower, so the zero above the diagonal of a diagonal
! block is not used). With X1 = (1+i, 2, 3-i, 4), X2 = (-1, i, 1, 2) (real
! parts for s and d):
!   bsrsv2 (bufferSize, analysis, solve)   L y = f, f = L X1, alpha = 1
!   bsrsm2 (bufferSize, analysis, solve)   L Y = 2 B, B = L [X1 X2] / 2
! must return X1 and [X1 X2], and Xbsrsv2_zeroPivot, Xbsrsm2_zeroPivot must
! then report no zero pivot (-1).
!!!!!!!!!!!!!!
!
program hipsparse_bsrsv2_bsrsm2_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 4, bd = 2, mb = 2, nnzb = 3, nrhs = 2
  integer(c_int), parameter :: browptr(mb+1) = (/0, 1, 3/), bcolind(nnzb) = (/0, 0, 1/)
  complex(c_double), parameter :: bval(nnzb*bd*bd) = (/2, 0, 1, 2,  1, 0, 0, 1,  2, 0, 1, 2/)
  complex(c_double), parameter :: x0(m*nrhs) = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (3.0d0, -1.0d0), &
       (4.0d0, 0.0d0), (-1.0d0, 0.0d0), (0.0d0, 1.0d0), (1.0d0, 0.0d0), (2.0d0, 0.0d0)/)
  complex(c_double), parameter :: one = (1.0d0, 0.0d0), two = (2.0d0, 0.0d0)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr, info = c_null_ptr
  type(c_ptr) :: dPtr, dIdx, dVal, dF, dY, dBuf
  complex(c_double) :: lmat(m,m), x(m*nrhs), b(m*nrhs)
  integer(c_int), target :: bufSize, pivot
  integer :: p

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_bsrsv2_bsrsm2_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descr))
  call hipsparseCheck(hipsparseSetMatFillMode(descr, HIPSPARSE_FILL_MODE_LOWER))
  call hipsparseCheck(hipsparseSetMatDiagType(descr, HIPSPARSE_DIAG_TYPE_NON_UNIT))
  call puti(browptr, dPtr)
  call puti(bcolind, dIdx)
  lmat = (0.0d0, 0.0d0)
  lmat(1,1) = 2
  lmat(2,1) = 1
  lmat(2,2) = 2
  lmat(3,1) = 1
  lmat(3,3) = 2
  lmat(4,2) = 1
  lmat(4,3) = 1
  lmat(4,4) = 2

  do p = 1, 4
    x = cast(p, x0)
    b(1:m) = matmul(lmat, x(1:m))
    b(m+1:2*m) = matmul(lmat, x(m+1:2*m))
    call put(p, bval, dVal)

    ! bsrsv2
    call put(p, b(1:m), dF)
    call zeros(p, m, dY)
    call hipsparseCheck(hipsparseCreateBsrsv2Info(info))
    bufSize = 0
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSbsrsv2_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descr, dVal, dPtr, dIdx, bd, info, c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDbsrsv2_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descr, dVal, dPtr, dIdx, bd, info, c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCbsrsv2_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descr, dVal, dPtr, dIdx, bd, info, c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZbsrsv2_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descr, dVal, dPtr, dIdx, bd, info, c_loc(bufSize)))
    end select
    call hipCheck(hipMalloc(dBuf, int(max(bufSize, 1), c_size_t)))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSbsrsv2_analysis(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descr, dVal, dPtr, dIdx, bd, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseSbsrsv2_solve(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, hs(p, one, 1), descr, dVal, dPtr, dIdx, bd, info, &
           dF, dY, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDbsrsv2_analysis(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descr, dVal, dPtr, dIdx, bd, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseDbsrsv2_solve(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, hs(p, one, 1), descr, dVal, dPtr, dIdx, bd, info, &
           dF, dY, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCbsrsv2_analysis(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descr, dVal, dPtr, dIdx, bd, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseCbsrsv2_solve(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, hs(p, one, 1), descr, dVal, dPtr, dIdx, bd, info, &
           dF, dY, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZbsrsv2_analysis(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descr, dVal, dPtr, dIdx, bd, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseZbsrsv2_solve(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, hs(p, one, 1), descr, dVal, dPtr, dIdx, bd, info, &
           dF, dY, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    end select
    call check("bsrsv2_solve y", p, get(p, dY, m), x(1:m))
    pivot = -2
    call hipsparseCheck(hipsparseXbsrsv2_zeroPivot(handle, info, c_loc(pivot)))
    call checki("hipsparseXbsrsv2_zeroPivot", (/pivot/), (/-1/))
    call hipsparseCheck(hipsparseDestroyBsrsv2Info(info))
    call hipCheck(hipFree(dBuf))
    call hipCheck(hipFree(dF))
    call hipCheck(hipFree(dY))

    ! bsrsm2 with alpha = 2
    call put(p, b / 2, dF)
    call zeros(p, m*nrhs, dY)
    call hipsparseCheck(hipsparseCreateBsrsm2Info(info))
    bufSize = 0
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSbsrsm2_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, nnzb, descr, &
           dVal, dPtr, dIdx, bd, info, c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDbsrsm2_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, nnzb, descr, &
           dVal, dPtr, dIdx, bd, info, c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCbsrsm2_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, nnzb, descr, &
           dVal, dPtr, dIdx, bd, info, c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZbsrsm2_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, nnzb, descr, &
           dVal, dPtr, dIdx, bd, info, c_loc(bufSize)))
    end select
    call hipCheck(hipMalloc(dBuf, int(max(bufSize, 1), c_size_t)))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSbsrsm2_analysis(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, nnzb, descr, &
           dVal, dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseSbsrsm2_solve(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, nnzb, hs(p, two, 2), &
           descr, dVal, dPtr, dIdx, bd, info, dF, m, dY, m, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDbsrsm2_analysis(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, nnzb, descr, &
           dVal, dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseDbsrsm2_solve(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, nnzb, hs(p, two, 2), &
           descr, dVal, dPtr, dIdx, bd, info, dF, m, dY, m, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCbsrsm2_analysis(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, nnzb, descr, &
           dVal, dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseCbsrsm2_solve(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, nnzb, hs(p, two, 2), &
           descr, dVal, dPtr, dIdx, bd, info, dF, m, dY, m, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZbsrsm2_analysis(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, nnzb, descr, &
           dVal, dPtr, dIdx, bd, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseZbsrsm2_solve(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nrhs, nnzb, hs(p, two, 2), &
           descr, dVal, dPtr, dIdx, bd, info, dF, m, dY, m, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    end select
    call check("bsrsm2_solve Y", p, get(p, dY, m*nrhs), x)
    pivot = -2
    call hipsparseCheck(hipsparseXbsrsm2_zeroPivot(handle, info, c_loc(pivot)))
    call checki("hipsparseXbsrsm2_zeroPivot", (/pivot/), (/-1/))
    call hipsparseCheck(hipsparseDestroyBsrsm2Info(info))
    call hipCheck(hipFree(dBuf))
    call hipCheck(hipFree(dF))
    call hipCheck(hipFree(dY))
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
end program hipsparse_bsrsv2_bsrsm2_variants
