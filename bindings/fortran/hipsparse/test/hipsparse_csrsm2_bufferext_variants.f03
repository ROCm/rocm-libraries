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
! hipsparse csrsm2 and csrsv2 with bufferSizeExt, their zero pivot queries,
! and the bufferSizeExt queries of csric02, csrilu02 and bsrsv2, in every
! precision (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! L is the 3x3 lower triangular matrix [2 . . / 1 2 . / 3 1 2] in CSR. With
! X1 = (1+i, 2, 3-i) and X2 = (-1, i, 1) (real parts for s and d):
!   csrsm2 (bufferSizeExt, analysis, solve)   L Y = 2 B in place,
!     B = L [X1 X2] / 2, must give [X1 X2]
!   csrsv2 (bufferSizeExt, analysis, solve)   L y = f, f = L X1, must give X1
! after which Xcsrsm2_zeroPivot and Xcsrsv2_zeroPivot report no zero pivot.
! csric02_bufferSizeExt and csrilu02_bufferSizeExt (on L) and
! bsrsv2_bufferSizeExt (on the 2x2 block diagonal BSR matrix with blocks
! [2 . / 1 2]) must succeed and write a size.
!!!!!!!!!!!!!!
!
program hipsparse_csrsm2_bufferext_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 3, nnz = 6, nrhs = 2, bd = 2, mb = 2, nnzb = 2
  integer(c_int), parameter :: rowptr(m+1) = (/0, 1, 3, 6/), colind(nnz) = (/0, 0, 1, 0, 1, 2/)
  complex(c_double), parameter :: lval(nnz) = (/2, 1, 2, 3, 1, 2/)
  integer(c_int), parameter :: browptr(mb+1) = (/0, 1, 2/), bcolind(nnzb) = (/0, 1/)
  complex(c_double), parameter :: bval(nnzb*bd*bd) = (/2, 0, 1, 2,  2, 0, 1, 2/)
  complex(c_double), parameter :: x0(m*nrhs) = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (3.0d0, -1.0d0), &
       (-1.0d0, 0.0d0), (0.0d0, 1.0d0), (1.0d0, 0.0d0)/)
  complex(c_double), parameter :: one = (1.0d0, 0.0d0), two = (2.0d0, 0.0d0)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr, info = c_null_ptr
  type(c_ptr) :: dPtr, dIdx, dVal, dBPtr, dBIdx, dBVal, dB, dY, dBuf
  complex(c_double) :: lmat(m,m), x(m*nrhs), b(m*nrhs)
  integer(c_size_t), target :: bufSize
  integer(c_int), target :: pivot
  integer :: p

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_csrsm2_bufferext_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descr))
  call hipsparseCheck(hipsparseSetMatFillMode(descr, HIPSPARSE_FILL_MODE_LOWER))
  call hipsparseCheck(hipsparseSetMatDiagType(descr, HIPSPARSE_DIAG_TYPE_NON_UNIT))
  call puti(rowptr, dPtr)
  call puti(colind, dIdx)
  call puti(browptr, dBPtr)
  call puti(bcolind, dBIdx)
  lmat = (0.0d0, 0.0d0)
  lmat(1,1) = 2
  lmat(2,1) = 1
  lmat(2,2) = 2
  lmat(3,1) = 3
  lmat(3,2) = 1
  lmat(3,3) = 2

  do p = 1, 4
    x = cast(p, x0)
    b(1:m) = matmul(lmat, x(1:m))
    b(m+1:2*m) = matmul(lmat, x(m+1:2*m))
    call put(p, lval, dVal)
    call put(p, bval, dBVal)

    ! csrsm2, in place on B
    call put(p, b / 2, dB)
    call hipsparseCheck(hipsparseCreateCsrsm2Info(info))
    bufSize = -1
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrsm2_bufferSizeExt(handle, 0, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nrhs, nnz, hs(p, two, 1), descr, dVal, dPtr, dIdx, dB, m, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDcsrsm2_bufferSizeExt(handle, 0, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nrhs, nnz, hs(p, two, 1), descr, dVal, dPtr, dIdx, dB, m, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCcsrsm2_bufferSizeExt(handle, 0, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nrhs, nnz, hs(p, two, 1), descr, dVal, dPtr, dIdx, dB, m, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZcsrsm2_bufferSizeExt(handle, 0, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nrhs, nnz, hs(p, two, 1), descr, dVal, dPtr, dIdx, dB, m, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, c_loc(bufSize)))
    end select
    call size_ok("csrsm2_bufferSizeExt", p)
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrsm2_analysis(handle, 0, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nrhs, nnz, hs(p, two, 1), descr, dVal, dPtr, dIdx, dB, m, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseScsrsm2_solve(handle, 0, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nrhs, nnz, hs(p, two, 1), descr, dVal, dPtr, dIdx, dB, m, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDcsrsm2_analysis(handle, 0, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nrhs, nnz, hs(p, two, 1), descr, dVal, dPtr, dIdx, dB, m, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseDcsrsm2_solve(handle, 0, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nrhs, nnz, hs(p, two, 1), descr, dVal, dPtr, dIdx, dB, m, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCcsrsm2_analysis(handle, 0, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nrhs, nnz, hs(p, two, 1), descr, dVal, dPtr, dIdx, dB, m, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseCcsrsm2_solve(handle, 0, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nrhs, nnz, hs(p, two, 1), descr, dVal, dPtr, dIdx, dB, m, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZcsrsm2_analysis(handle, 0, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nrhs, nnz, hs(p, two, 1), descr, dVal, dPtr, dIdx, dB, m, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseZcsrsm2_solve(handle, 0, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nrhs, nnz, hs(p, two, 1), descr, dVal, dPtr, dIdx, dB, m, info, &
           HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    end select
    call check("csrsm2_solve X", p, get(p, dB, m*nrhs), x)
    pivot = -2
    call hipsparseCheck(hipsparseXcsrsm2_zeroPivot(handle, info, c_loc(pivot)))
    call checki("hipsparseXcsrsm2_zeroPivot", (/pivot/), (/-1/))
    call hipsparseCheck(hipsparseDestroyCsrsm2Info(info))
    call hipCheck(hipFree(dBuf))
    call hipCheck(hipFree(dB))

    ! csrsv2 with bufferSizeExt
    call put(p, b(1:m), dB)
    call zeros(p, m, dY)
    call hipsparseCheck(hipsparseCreateCsrsv2Info(info))
    bufSize = -1
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrsv2_bufferSizeExt(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nnz, descr, &
           dVal, dPtr, dIdx, info, c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDcsrsv2_bufferSizeExt(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nnz, descr, &
           dVal, dPtr, dIdx, info, c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCcsrsv2_bufferSizeExt(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nnz, descr, &
           dVal, dPtr, dIdx, info, c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZcsrsv2_bufferSizeExt(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nnz, descr, &
           dVal, dPtr, dIdx, info, c_loc(bufSize)))
    end select
    call size_ok("csrsv2_bufferSizeExt", p)
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrsv2_analysis(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nnz, descr, &
           dVal, dPtr, dIdx, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseScsrsv2_solve(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nnz, hs(p, one, 2), &
           descr, dVal, dPtr, dIdx, info, dB, dY, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDcsrsv2_analysis(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nnz, descr, &
           dVal, dPtr, dIdx, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseDcsrsv2_solve(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nnz, hs(p, one, 2), &
           descr, dVal, dPtr, dIdx, info, dB, dY, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCcsrsv2_analysis(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nnz, descr, &
           dVal, dPtr, dIdx, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseCcsrsv2_solve(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nnz, hs(p, one, 2), &
           descr, dVal, dPtr, dIdx, info, dB, dY, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZcsrsv2_analysis(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nnz, descr, &
           dVal, dPtr, dIdx, info, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
      call hipsparseCheck(hipsparseZcsrsv2_solve(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nnz, hs(p, one, 2), &
           descr, dVal, dPtr, dIdx, info, dB, dY, HIPSPARSE_SOLVE_POLICY_NO_LEVEL, dBuf))
    end select
    call check("csrsv2_solve y", p, get(p, dY, m), x(1:m))
    pivot = -2
    call hipsparseCheck(hipsparseXcsrsv2_zeroPivot(handle, info, c_loc(pivot)))
    call checki("hipsparseXcsrsv2_zeroPivot", (/pivot/), (/-1/))
    call hipsparseCheck(hipsparseDestroyCsrsv2Info(info))
    call hipCheck(hipFree(dBuf))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dY))

    ! csric02_bufferSizeExt
    call hipsparseCheck(hipsparseCreateCsric02Info(info))
    bufSize = -1
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsric02_bufferSizeExt(handle, m, nnz, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDcsric02_bufferSizeExt(handle, m, nnz, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCcsric02_bufferSizeExt(handle, m, nnz, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZcsric02_bufferSizeExt(handle, m, nnz, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    end select
    call size_ok("csric02_bufferSizeExt", p)
    call hipsparseCheck(hipsparseDestroyCsric02Info(info))

    ! csrilu02_bufferSizeExt
    call hipsparseCheck(hipsparseCreateCsrilu02Info(info))
    bufSize = -1
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrilu02_bufferSizeExt(handle, m, nnz, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDcsrilu02_bufferSizeExt(handle, m, nnz, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCcsrilu02_bufferSizeExt(handle, m, nnz, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZcsrilu02_bufferSizeExt(handle, m, nnz, descr, dVal, dPtr, dIdx, info, &
           c_loc(bufSize)))
    end select
    call size_ok("csrilu02_bufferSizeExt", p)
    call hipsparseCheck(hipsparseDestroyCsrilu02Info(info))

    ! bsrsv2_bufferSizeExt
    call hipsparseCheck(hipsparseCreateBsrsv2Info(info))
    bufSize = -1
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSbsrsv2_bufferSizeExt(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descr, dBVal, dBPtr, dBIdx, bd, info, c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDbsrsv2_bufferSizeExt(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descr, dBVal, dBPtr, dBIdx, bd, info, c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCbsrsv2_bufferSizeExt(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descr, dBVal, dBPtr, dBIdx, bd, info, c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZbsrsv2_bufferSizeExt(handle, HIPSPARSE_DIRECTION_ROW, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nnzb, descr, dBVal, dBPtr, dBIdx, bd, info, c_loc(bufSize)))
    end select
    call size_ok("bsrsv2_bufferSizeExt", p)
    call hipsparseCheck(hipsparseDestroyBsrsv2Info(info))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBVal))
  end do

  call hipCheck(hipFree(dPtr))
  call hipCheck(hipFree(dIdx))
  call hipCheck(hipFree(dBPtr))
  call hipCheck(hipFree(dBIdx))
  call hipsparseCheck(hipsparseDestroyMatDescr(descr))
  call hipsparseCheck(hipsparseDestroy(handle))
  write(*,*) "PASSED!"

contains

  ! A size query must have written a size (bufSize starts at -1).
  subroutine size_ok(what, p)
    character(len=*), intent(in) :: what
    integer, intent(in) :: p
    if (bufSize < 0) then
      write(*,*) "FAILED! hipsparse", pname(p), what, " did not write the size: ", bufSize
      call exit(1)
    end if
  end subroutine size_ok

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
end program hipsparse_csrsm2_bufferext_variants
