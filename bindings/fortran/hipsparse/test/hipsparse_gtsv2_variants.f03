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
! hipsparse tridiagonal solvers gtsv2, gtsv2_nopivot and gtsv2StridedBatch
! in every precision, with their buffer size queries (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! A is the 4x4 tridiagonal matrix tridiag(-1, 4, -1). The right-hand sides are
! B = A X for X1 = (1+i, 2, 3-i, 4) and X2 = (-1, i, 1, 2) (real parts for s
! and d), so every solver must return X1 and X2:
!   gtsv2, gtsv2_nopivot   one 4x2 right-hand side matrix (ldb = 4)
!   gtsv2StridedBatch      two systems with the same A, batch stride 4
!!!!!!!!!!!!!!
!
program hipsparse_gtsv2_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 4, nrhs = 2
  complex(c_double), parameter :: dl0(m) = (/0, -1, -1, -1/), d0(m) = (/4, 4, 4, 4/), du0(m) = (/-1, -1, -1, 0/)
  complex(c_double), parameter :: x0(m*nrhs) = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (3.0d0, -1.0d0), &
       (4.0d0, 0.0d0), (-1.0d0, 0.0d0), (0.0d0, 1.0d0), (1.0d0, 0.0d0), (2.0d0, 0.0d0)/)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: dDl, dD, dDu, dB, dBuf
  complex(c_double) :: x(m*nrhs), b(m*nrhs)
  integer(c_size_t), target :: bufSize
  integer :: p, ks

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_gtsv2_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))

  do p = 1, 4
    x = cast(p, x0)
    b(1:m) = tri(x(1:m))
    b(m+1:2*m) = tri(x(m+1:2*m))
    ! ks = 1: gtsv2, 2: gtsv2_nopivot, 3: gtsv2StridedBatch
    do ks = 1, 3
      if (ks < 3) then
        call put(p, dl0, dDl)
        call put(p, d0, dD)
        call put(p, du0, dDu)
      else
        call put(p, (/dl0, dl0/), dDl)
        call put(p, (/d0, d0/), dD)
        call put(p, (/du0, du0/), dDu)
      end if
      call put(p, b, dB)
      bufSize = 0
      call query(p, ks)
      call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
      call solve(p, ks)
      select case (ks)
      case (1)
        call check("gtsv2 X", p, get(p, dB, m*nrhs), x)
      case (2)
        call check("gtsv2_nopivot X", p, get(p, dB, m*nrhs), x)
      case (3)
        call check("gtsv2StridedBatch X", p, get(p, dB, m*nrhs), x)
      end select
      call hipCheck(hipFree(dBuf))
      call hipCheck(hipFree(dDl))
      call hipCheck(hipFree(dD))
      call hipCheck(hipFree(dDu))
      call hipCheck(hipFree(dB))
    end do
  end do

  call hipsparseCheck(hipsparseDestroy(handle))
  write(*,*) "PASSED!"

contains

  ! A v for the tridiagonal A.
  function tri(v) result(w)
    complex(c_double), intent(in) :: v(m)
    complex(c_double) :: w(m)
    integer :: i
    do i = 1, m
      w(i) = d0(i) * v(i)
      if (i > 1) w(i) = w(i) + dl0(i) * v(i-1)
      if (i < m) w(i) = w(i) + du0(i) * v(i+1)
    end do
  end function tri

  ! The buffer size query of solver ks (see the main loop) in precision p, into bufSize.
  subroutine query(p, ks)
    integer, intent(in) :: p, ks
    select case (ks * 10 + p)
    case (11)
      call hipsparseCheck(hipsparseSgtsv2_bufferSizeExt(handle, m, nrhs, dDl, dD, dDu, dB, m, c_loc(bufSize)))
    case (12)
      call hipsparseCheck(hipsparseDgtsv2_bufferSizeExt(handle, m, nrhs, dDl, dD, dDu, dB, m, c_loc(bufSize)))
    case (13)
      call hipsparseCheck(hipsparseCgtsv2_bufferSizeExt(handle, m, nrhs, dDl, dD, dDu, dB, m, c_loc(bufSize)))
    case (14)
      call hipsparseCheck(hipsparseZgtsv2_bufferSizeExt(handle, m, nrhs, dDl, dD, dDu, dB, m, c_loc(bufSize)))
    case (21)
      call hipsparseCheck(hipsparseSgtsv2_nopivot_bufferSizeExt(handle, m, nrhs, dDl, dD, dDu, dB, m, c_loc(bufSize)))
    case (22)
      call hipsparseCheck(hipsparseDgtsv2_nopivot_bufferSizeExt(handle, m, nrhs, dDl, dD, dDu, dB, m, c_loc(bufSize)))
    case (23)
      call hipsparseCheck(hipsparseCgtsv2_nopivot_bufferSizeExt(handle, m, nrhs, dDl, dD, dDu, dB, m, c_loc(bufSize)))
    case (24)
      call hipsparseCheck(hipsparseZgtsv2_nopivot_bufferSizeExt(handle, m, nrhs, dDl, dD, dDu, dB, m, c_loc(bufSize)))
    case (31)
      call hipsparseCheck(hipsparseSgtsv2StridedBatch_bufferSizeExt(handle, m, dDl, dD, dDu, dB, nrhs, m, &
           c_loc(bufSize)))
    case (32)
      call hipsparseCheck(hipsparseDgtsv2StridedBatch_bufferSizeExt(handle, m, dDl, dD, dDu, dB, nrhs, m, &
           c_loc(bufSize)))
    case (33)
      call hipsparseCheck(hipsparseCgtsv2StridedBatch_bufferSizeExt(handle, m, dDl, dD, dDu, dB, nrhs, m, &
           c_loc(bufSize)))
    case (34)
      call hipsparseCheck(hipsparseZgtsv2StridedBatch_bufferSizeExt(handle, m, dDl, dD, dDu, dB, nrhs, m, &
           c_loc(bufSize)))
    end select
  end subroutine query

  ! Solver ks in precision p, with the buffer dBuf.
  subroutine solve(p, ks)
    integer, intent(in) :: p, ks
    select case (ks * 10 + p)
    case (11)
      call hipsparseCheck(hipsparseSgtsv2(handle, m, nrhs, dDl, dD, dDu, dB, m, dBuf))
    case (12)
      call hipsparseCheck(hipsparseDgtsv2(handle, m, nrhs, dDl, dD, dDu, dB, m, dBuf))
    case (13)
      call hipsparseCheck(hipsparseCgtsv2(handle, m, nrhs, dDl, dD, dDu, dB, m, dBuf))
    case (14)
      call hipsparseCheck(hipsparseZgtsv2(handle, m, nrhs, dDl, dD, dDu, dB, m, dBuf))
    case (21)
      call hipsparseCheck(hipsparseSgtsv2_nopivot(handle, m, nrhs, dDl, dD, dDu, dB, m, dBuf))
    case (22)
      call hipsparseCheck(hipsparseDgtsv2_nopivot(handle, m, nrhs, dDl, dD, dDu, dB, m, dBuf))
    case (23)
      call hipsparseCheck(hipsparseCgtsv2_nopivot(handle, m, nrhs, dDl, dD, dDu, dB, m, dBuf))
    case (24)
      call hipsparseCheck(hipsparseZgtsv2_nopivot(handle, m, nrhs, dDl, dD, dDu, dB, m, dBuf))
    case (31)
      call hipsparseCheck(hipsparseSgtsv2StridedBatch(handle, m, dDl, dD, dDu, dB, nrhs, m, dBuf))
    case (32)
      call hipsparseCheck(hipsparseDgtsv2StridedBatch(handle, m, dDl, dD, dDu, dB, nrhs, m, dBuf))
    case (33)
      call hipsparseCheck(hipsparseCgtsv2StridedBatch(handle, m, dDl, dD, dDu, dB, nrhs, m, dBuf))
    case (34)
      call hipsparseCheck(hipsparseZgtsv2StridedBatch(handle, m, dDl, dD, dDu, dB, nrhs, m, dBuf))
    end select
  end subroutine solve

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
end program hipsparse_gtsv2_variants
