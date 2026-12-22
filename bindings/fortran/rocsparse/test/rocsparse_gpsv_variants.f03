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
! rocSPARSE interleaved batched pentadiagonal solver, s, d and c (Fortran 2003)
!
! The z precision has its own test (zgpsv_interleaved_batch). For s, d and c:
! queries the buffer size and solves two 6x6 diagonally dominant pentadiagonal
! systems stored interleaved with a batch stride of 2 (QR algorithm). System
! b has d = 10+b+i, dl = du = -1, ds = -2+i, dw = -2-i (the real precisions
! drop the imaginary parts). The right-hand sides are A*x for a known x with
! small integer entries and the solutions are checked against x.
!!!!!!!!!!!!!!

program rocsparse_gpsv_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  type(c_ptr) :: handle = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_gpsv_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call run_s(handle)
  call run_d(handle)
  call run_c(handle)
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  write(*,*) "PASSED!"

contains

  ! Fails when the relative error of entry i is above tol.
  subroutine check(what, i, err, tol)
    character(*), intent(in) :: what
    integer, intent(in) :: i
    real(c_double), intent(in) :: err, tol

    if (err > tol) then
      write(*,*) "FAILED! ", what, ": entry ", i, " relative error ", err
      call exit(1)
    end if
  end subroutine check

  ! Fails when an integer output differs from the expected value.
  subroutine checki(what, i, got, expected)
    character(*), intent(in) :: what
    integer, intent(in) :: i
    integer(c_int), intent(in) :: got, expected

    if (got /= expected) then
      write(*,*) "FAILED! ", what, ": entry ", i, " is ", got, " expected ", expected
      call exit(1)
    end if
  end subroutine checki

  ! sgpsv_interleaved_batch with its buffer size query.
  subroutine run_s(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_float
    integer(c_int), parameter :: m = 6, bc = 2, stride = 2
    integer(c_size_t), parameter :: es = 4
    real(c_double), parameter :: tol = 1.0d-4
    ! Entry r of system b at index (r-1)*stride + b + 1 (stride >= bc).
    real(wp), target :: hds(m*stride), hdl(m*stride), hd(m*stride), hdu(m*stride), hdw(m*stride)
    real(wp), target :: hx(m*stride), hxe(m*stride)
    real(wp) :: xs(m)
    type(c_ptr) :: dds = c_null_ptr, ddl = c_null_ptr, dd = c_null_ptr, ddu = c_null_ptr, ddw = c_null_ptr
    type(c_ptr) :: dx = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: b, r, k

    ! System b: d = 10+b (+i), dl = du = -1, ds = -2 (+i), dw = -2 (-i), known x(r) = r+b (+(b-r)i)
    hds = real(0, wp)
    hdl = real(0, wp)
    hd = real(0, wp)
    hdu = real(0, wp)
    hdw = real(0, wp)
    do b = 0, bc - 1
      do r = 1, m
        xs(r) = real(r + b, wp)
      end do
      do r = 1, m
        k = (r-1)*stride + b + 1
        hd(k) = real(10 + b, wp)
        if (r > 2) hds(k) = real(-2, wp)
        if (r > 1) hdl(k) = real(-1, wp)
        if (r < m) hdu(k) = real(-1, wp)
        if (r < m - 1) hdw(k) = real(-2, wp)
        hxe(k) = xs(r)
        hx(k) = hd(k)*xs(r)
        if (r > 2) hx(k) = hx(k) + hds(k)*xs(r-2)
        if (r > 1) hx(k) = hx(k) + hdl(k)*xs(r-1)
        if (r < m) hx(k) = hx(k) + hdu(k)*xs(r+1)
        if (r < m - 1) hx(k) = hx(k) + hdw(k)*xs(r+2)
      end do
    end do

    call hipCheck(hipMalloc(dds, m*stride*es))
    call hipCheck(hipMalloc(ddl, m*stride*es))
    call hipCheck(hipMalloc(dd, m*stride*es))
    call hipCheck(hipMalloc(ddu, m*stride*es))
    call hipCheck(hipMalloc(ddw, m*stride*es))
    call hipCheck(hipMalloc(dx, m*stride*es))
    call hipCheck(hipMemcpy(dds, c_loc(hds(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddl, c_loc(hdl(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(hd(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(hdu(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddw, c_loc(hdw(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dx, c_loc(hx(1)), m*stride*es, hipMemcpyHostToDevice))

    call rocsparseCheck(rocsparse_sgpsv_interleaved_batch_buffer_size(handle, rocsparse_gpsv_interleaved_alg_qr, m, &
         dds, ddl, dd, ddu, ddw, dx, bc, stride, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_sgpsv_interleaved_batch(handle, rocsparse_gpsv_interleaved_alg_qr, m, &
         dds, ddl, dd, ddu, ddw, dx, bc, stride, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hx(1)), dx, m*stride*es, hipMemcpyDeviceToHost))
    do k = 1, m*stride
      call check("rocsparse_sgpsv_interleaved_batch", k, &
           real(abs(hx(k) - hxe(k)) / max(1.0_wp, abs(hxe(k))), c_double), tol)
    end do

    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(dds))
    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(ddw))
    call hipCheck(hipFree(dx))
  end subroutine run_s

  ! dgpsv_interleaved_batch with its buffer size query.
  subroutine run_d(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_double
    integer(c_int), parameter :: m = 6, bc = 2, stride = 2
    integer(c_size_t), parameter :: es = 8
    real(c_double), parameter :: tol = 1.0d-10
    ! Entry r of system b at index (r-1)*stride + b + 1 (stride >= bc).
    real(wp), target :: hds(m*stride), hdl(m*stride), hd(m*stride), hdu(m*stride), hdw(m*stride)
    real(wp), target :: hx(m*stride), hxe(m*stride)
    real(wp) :: xs(m)
    type(c_ptr) :: dds = c_null_ptr, ddl = c_null_ptr, dd = c_null_ptr, ddu = c_null_ptr, ddw = c_null_ptr
    type(c_ptr) :: dx = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: b, r, k

    ! System b: d = 10+b (+i), dl = du = -1, ds = -2 (+i), dw = -2 (-i), known x(r) = r+b (+(b-r)i)
    hds = real(0, wp)
    hdl = real(0, wp)
    hd = real(0, wp)
    hdu = real(0, wp)
    hdw = real(0, wp)
    do b = 0, bc - 1
      do r = 1, m
        xs(r) = real(r + b, wp)
      end do
      do r = 1, m
        k = (r-1)*stride + b + 1
        hd(k) = real(10 + b, wp)
        if (r > 2) hds(k) = real(-2, wp)
        if (r > 1) hdl(k) = real(-1, wp)
        if (r < m) hdu(k) = real(-1, wp)
        if (r < m - 1) hdw(k) = real(-2, wp)
        hxe(k) = xs(r)
        hx(k) = hd(k)*xs(r)
        if (r > 2) hx(k) = hx(k) + hds(k)*xs(r-2)
        if (r > 1) hx(k) = hx(k) + hdl(k)*xs(r-1)
        if (r < m) hx(k) = hx(k) + hdu(k)*xs(r+1)
        if (r < m - 1) hx(k) = hx(k) + hdw(k)*xs(r+2)
      end do
    end do

    call hipCheck(hipMalloc(dds, m*stride*es))
    call hipCheck(hipMalloc(ddl, m*stride*es))
    call hipCheck(hipMalloc(dd, m*stride*es))
    call hipCheck(hipMalloc(ddu, m*stride*es))
    call hipCheck(hipMalloc(ddw, m*stride*es))
    call hipCheck(hipMalloc(dx, m*stride*es))
    call hipCheck(hipMemcpy(dds, c_loc(hds(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddl, c_loc(hdl(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(hd(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(hdu(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddw, c_loc(hdw(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dx, c_loc(hx(1)), m*stride*es, hipMemcpyHostToDevice))

    call rocsparseCheck(rocsparse_dgpsv_interleaved_batch_buffer_size(handle, rocsparse_gpsv_interleaved_alg_qr, m, &
         dds, ddl, dd, ddu, ddw, dx, bc, stride, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_dgpsv_interleaved_batch(handle, rocsparse_gpsv_interleaved_alg_qr, m, &
         dds, ddl, dd, ddu, ddw, dx, bc, stride, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hx(1)), dx, m*stride*es, hipMemcpyDeviceToHost))
    do k = 1, m*stride
      call check("rocsparse_dgpsv_interleaved_batch", k, &
           real(abs(hx(k) - hxe(k)) / max(1.0_wp, abs(hxe(k))), c_double), tol)
    end do

    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(dds))
    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(ddw))
    call hipCheck(hipFree(dx))
  end subroutine run_d

  ! cgpsv_interleaved_batch with its buffer size query.
  subroutine run_c(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_float
    integer(c_int), parameter :: m = 6, bc = 2, stride = 2
    integer(c_size_t), parameter :: es = 8
    real(c_double), parameter :: tol = 1.0d-4
    ! Entry r of system b at index (r-1)*stride + b + 1 (stride >= bc).
    complex(wp), target :: hds(m*stride), hdl(m*stride), hd(m*stride), hdu(m*stride), hdw(m*stride)
    complex(wp), target :: hx(m*stride), hxe(m*stride)
    complex(wp) :: xs(m)
    type(c_ptr) :: dds = c_null_ptr, ddl = c_null_ptr, dd = c_null_ptr, ddu = c_null_ptr, ddw = c_null_ptr
    type(c_ptr) :: dx = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: b, r, k

    ! System b: d = 10+b (+i), dl = du = -1, ds = -2 (+i), dw = -2 (-i), known x(r) = r+b (+(b-r)i)
    hds = cmplx(0, 0, wp)
    hdl = cmplx(0, 0, wp)
    hd = cmplx(0, 0, wp)
    hdu = cmplx(0, 0, wp)
    hdw = cmplx(0, 0, wp)
    do b = 0, bc - 1
      do r = 1, m
        xs(r) = cmplx(r + b, b - r, wp)
      end do
      do r = 1, m
        k = (r-1)*stride + b + 1
        hd(k) = cmplx(10 + b, 1, wp)
        if (r > 2) hds(k) = cmplx(-2, 1, wp)
        if (r > 1) hdl(k) = cmplx(-1, 0, wp)
        if (r < m) hdu(k) = cmplx(-1, 0, wp)
        if (r < m - 1) hdw(k) = cmplx(-2, -1, wp)
        hxe(k) = xs(r)
        hx(k) = hd(k)*xs(r)
        if (r > 2) hx(k) = hx(k) + hds(k)*xs(r-2)
        if (r > 1) hx(k) = hx(k) + hdl(k)*xs(r-1)
        if (r < m) hx(k) = hx(k) + hdu(k)*xs(r+1)
        if (r < m - 1) hx(k) = hx(k) + hdw(k)*xs(r+2)
      end do
    end do

    call hipCheck(hipMalloc(dds, m*stride*es))
    call hipCheck(hipMalloc(ddl, m*stride*es))
    call hipCheck(hipMalloc(dd, m*stride*es))
    call hipCheck(hipMalloc(ddu, m*stride*es))
    call hipCheck(hipMalloc(ddw, m*stride*es))
    call hipCheck(hipMalloc(dx, m*stride*es))
    call hipCheck(hipMemcpy(dds, c_loc(hds(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddl, c_loc(hdl(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(hd(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(hdu(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddw, c_loc(hdw(1)), m*stride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dx, c_loc(hx(1)), m*stride*es, hipMemcpyHostToDevice))

    call rocsparseCheck(rocsparse_cgpsv_interleaved_batch_buffer_size(handle, rocsparse_gpsv_interleaved_alg_qr, m, &
         dds, ddl, dd, ddu, ddw, dx, bc, stride, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_cgpsv_interleaved_batch(handle, rocsparse_gpsv_interleaved_alg_qr, m, &
         dds, ddl, dd, ddu, ddw, dx, bc, stride, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hx(1)), dx, m*stride*es, hipMemcpyDeviceToHost))
    do k = 1, m*stride
      call check("rocsparse_cgpsv_interleaved_batch", k, &
           real(abs(hx(k) - hxe(k)) / max(1.0_wp, abs(hxe(k))), c_double), tol)
    end do

    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(dds))
    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(ddw))
    call hipCheck(hipFree(dx))
  end subroutine run_c

end program rocsparse_gpsv_variants
