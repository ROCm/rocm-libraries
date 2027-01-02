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
! hipsparse interleaved batched tridiagonal and pentadiagonal solvers in every
! precision, with their buffer size queries (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! Two systems of size 4, stored interleaved (entry i of system k at i*2 + k):
!   gtsvInterleavedBatch   A = tridiag(-1, 4, -1)
!   gpsvInterleavedBatch   A pentadiagonal with ds = 1, dl = -1, d = 6,
!                          du = -1, dw = 1
! with the right-hand sides B = A X for X1 = (1+i, 2, 3-i, 4) and
! X2 = (-1, i, 1, 2) (real parts for s and d). Both must return X1 and X2.
! The algorithm is 0 (the default: Thomas for gtsv, QR for gpsv).
!!!!!!!!!!!!!!
!
program hipsparse_interleaved_batch_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 4, nb = 2
  complex(c_double), parameter :: ds0(m) = (/0, 0, 1, 1/), dl0(m) = (/0, -1, -1, -1/), d4(m) = (/4, 4, 4, 4/)
  complex(c_double), parameter :: d6(m) = (/6, 6, 6, 6/), du0(m) = (/-1, -1, -1, 0/), dw0(m) = (/1, 1, 0, 0/)
  complex(c_double), parameter :: zero(m) = (/0, 0, 0, 0/)
  complex(c_double), parameter :: x0(m*nb) = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (3.0d0, -1.0d0), &
       (4.0d0, 0.0d0), (-1.0d0, 0.0d0), (0.0d0, 1.0d0), (1.0d0, 0.0d0), (2.0d0, 0.0d0)/)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: dDs, dDl, dD, dDu, dDw, dX, dBuf
  complex(c_double) :: x(m*nb)
  integer(c_size_t), target :: bufSize
  integer :: p

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_interleaved_batch_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))

  do p = 1, 4
    x = cast(p, x0)

    ! gtsvInterleavedBatch
    call put(p, ilv(dl0, dl0), dDl)
    call put(p, ilv(d4, d4), dD)
    call put(p, ilv(du0, du0), dDu)
    call put(p, ilv(band(zero, dl0, d4, du0, zero, x(1:m)), band(zero, dl0, d4, du0, zero, x(m+1:2*m))), dX)
    bufSize = 0
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSgtsvInterleavedBatch_bufferSizeExt(handle, 0, m, dDl, dD, dDu, dX, nb, &
           c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDgtsvInterleavedBatch_bufferSizeExt(handle, 0, m, dDl, dD, dDu, dX, nb, &
           c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCgtsvInterleavedBatch_bufferSizeExt(handle, 0, m, dDl, dD, dDu, dX, nb, &
           c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZgtsvInterleavedBatch_bufferSizeExt(handle, 0, m, dDl, dD, dDu, dX, nb, &
           c_loc(bufSize)))
    end select
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSgtsvInterleavedBatch(handle, 0, m, dDl, dD, dDu, dX, nb, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDgtsvInterleavedBatch(handle, 0, m, dDl, dD, dDu, dX, nb, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCgtsvInterleavedBatch(handle, 0, m, dDl, dD, dDu, dX, nb, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZgtsvInterleavedBatch(handle, 0, m, dDl, dD, dDu, dX, nb, dBuf))
    end select
    call check("gtsvInterleavedBatch X", p, get(p, dX, m*nb), ilv(x(1:m), x(m+1:2*m)))
    call hipCheck(hipFree(dBuf))
    call hipCheck(hipFree(dDl))
    call hipCheck(hipFree(dD))
    call hipCheck(hipFree(dDu))
    call hipCheck(hipFree(dX))

    ! gpsvInterleavedBatch
    call put(p, ilv(ds0, ds0), dDs)
    call put(p, ilv(dl0, dl0), dDl)
    call put(p, ilv(d6, d6), dD)
    call put(p, ilv(du0, du0), dDu)
    call put(p, ilv(dw0, dw0), dDw)
    call put(p, ilv(band(ds0, dl0, d6, du0, dw0, x(1:m)), band(ds0, dl0, d6, du0, dw0, x(m+1:2*m))), dX)
    bufSize = 0
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSgpsvInterleavedBatch_bufferSizeExt(handle, 0, m, dDs, dDl, dD, dDu, dDw, dX, nb, &
           c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDgpsvInterleavedBatch_bufferSizeExt(handle, 0, m, dDs, dDl, dD, dDu, dDw, dX, nb, &
           c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCgpsvInterleavedBatch_bufferSizeExt(handle, 0, m, dDs, dDl, dD, dDu, dDw, dX, nb, &
           c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZgpsvInterleavedBatch_bufferSizeExt(handle, 0, m, dDs, dDl, dD, dDu, dDw, dX, nb, &
           c_loc(bufSize)))
    end select
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSgpsvInterleavedBatch(handle, 0, m, dDs, dDl, dD, dDu, dDw, dX, nb, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDgpsvInterleavedBatch(handle, 0, m, dDs, dDl, dD, dDu, dDw, dX, nb, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCgpsvInterleavedBatch(handle, 0, m, dDs, dDl, dD, dDu, dDw, dX, nb, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZgpsvInterleavedBatch(handle, 0, m, dDs, dDl, dD, dDu, dDw, dX, nb, dBuf))
    end select
    call check("gpsvInterleavedBatch X", p, get(p, dX, m*nb), ilv(x(1:m), x(m+1:2*m)))
    call hipCheck(hipFree(dBuf))
    call hipCheck(hipFree(dDs))
    call hipCheck(hipFree(dDl))
    call hipCheck(hipFree(dD))
    call hipCheck(hipFree(dDu))
    call hipCheck(hipFree(dDw))
    call hipCheck(hipFree(dX))
  end do

  call hipsparseCheck(hipsparseDestroy(handle))
  write(*,*) "PASSED!"

contains

  ! Interleave two vectors of size m: entry i of u then entry i of v.
  function ilv(u, v) result(w)
    complex(c_double), intent(in) :: u(m), v(m)
    complex(c_double) :: w(2*m)
    w(1:2*m:2) = u
    w(2:2*m:2) = v
  end function ilv

  ! A v for the pentadiagonal A with diagonals ds, dl, d, du, dw.
  function band(ds, dl, d, du, dw, v) result(w)
    complex(c_double), intent(in) :: ds(m), dl(m), d(m), du(m), dw(m), v(m)
    complex(c_double) :: w(m)
    integer :: i
    do i = 1, m
      w(i) = d(i) * v(i)
      if (i > 1) w(i) = w(i) + dl(i) * v(i-1)
      if (i > 2) w(i) = w(i) + ds(i) * v(i-2)
      if (i < m) w(i) = w(i) + du(i) * v(i+1)
      if (i < m - 1) w(i) = w(i) + dw(i) * v(i+2)
    end do
  end function band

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
end program hipsparse_interleaved_batch_variants
