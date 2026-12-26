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
! rocSPARSE batched tridiagonal solvers in every precision (Fortran 2003)
!
! For s, d, c and z: solves two 4x4 diagonally dominant tridiagonal systems
! (system b has d = 4+b+i, dl = -1, du = 1+i; the real precisions drop the
! imaginary parts) at once, first stored one after the other with a batch
! stride of 5 (rocsparse_Xgtsv_no_pivot_strided_batch), then interleaved with
! a batch stride of 2 (rocsparse_Xgtsv_interleaved_batch, QR algorithm), each
! after its buffer size query. The right-hand sides are T*x for a known x with
! small integer entries and the solutions are checked against x.
!!!!!!!!!!!!!!

program rocsparse_gtsv_batch_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  type(c_ptr) :: handle = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_gtsv_batch_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call run_s(handle)
  call run_d(handle)
  call run_c(handle)
  call run_z(handle)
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

  ! sgtsv_no_pivot_strided_batch and sgtsv_interleaved_batch with their buffer size queries.
  subroutine run_s(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_float
    integer(c_int), parameter :: m = 4, bc = 2, sstride = 5, istride = 2
    integer(c_size_t), parameter :: es = 4
    real(c_double), parameter :: tol = 1.0d-4
    ! Strided layout: entry r of system b at index b*sstride + r (sstride >= m).
    real(wp), target :: sdl(sstride*bc), sd(sstride*bc), sdu(sstride*bc), sx(sstride*bc), sxe(sstride*bc)
    ! Interleaved layout: entry r of system b at index (r-1)*istride + b + 1 (istride >= bc).
    real(wp), target :: idl(m*istride), id(m*istride), idu(m*istride), ix(m*istride), ixe(m*istride)
    real(wp) :: xs(m)
    type(c_ptr) :: ddl = c_null_ptr, dd = c_null_ptr, ddu = c_null_ptr, dx = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: b, r, k

    ! System b: d = 4+b (+i), dl = -1, du = 1 (+i), known solution x(r) = r+b (+(r-b)i)
    sdl = real(0, wp)
    sd = real(1, wp)
    sdu = real(0, wp)
    sx = real(0, wp)
    sxe = real(0, wp)
    idl = real(0, wp)
    id = real(1, wp)
    idu = real(0, wp)
    ix = real(0, wp)
    ixe = real(0, wp)
    do b = 0, bc - 1
      do r = 1, m
        xs(r) = real(r + b, wp)
      end do
      do r = 1, m
        k = b*sstride + r
        sd(k) = real(4 + b, wp)
        if (r > 1) sdl(k) = real(-1, wp)
        if (r < m) sdu(k) = real(1, wp)
        sxe(k) = xs(r)
        sx(k) = sd(k)*xs(r)
        if (r > 1) sx(k) = sx(k) + sdl(k)*xs(r-1)
        if (r < m) sx(k) = sx(k) + sdu(k)*xs(r+1)
        k = (r-1)*istride + b + 1
        id(k) = sd(b*sstride + r)
        idl(k) = sdl(b*sstride + r)
        idu(k) = sdu(b*sstride + r)
        ixe(k) = sxe(b*sstride + r)
        ix(k) = sx(b*sstride + r)
      end do
    end do

    ! Strided batch, no pivoting
    call hipCheck(hipMalloc(ddl, sstride*bc*es))
    call hipCheck(hipMalloc(dd, sstride*bc*es))
    call hipCheck(hipMalloc(ddu, sstride*bc*es))
    call hipCheck(hipMalloc(dx, sstride*bc*es))
    call hipCheck(hipMemcpy(ddl, c_loc(sdl(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(sd(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(sdu(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dx, c_loc(sx(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_sgtsv_no_pivot_strided_batch_buffer_size(handle, m, ddl, dd, ddu, dx, bc, sstride, &
         c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_sgtsv_no_pivot_strided_batch(handle, m, ddl, dd, ddu, dx, bc, sstride, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(sx(1)), dx, sstride*bc*es, hipMemcpyDeviceToHost))
    do b = 0, bc - 1
      do r = 1, m
        k = b*sstride + r
        call check("rocsparse_sgtsv_no_pivot_strided_batch", k, &
             real(abs(sx(k) - sxe(k)) / max(1.0_wp, abs(sxe(k))), c_double), tol)
      end do
    end do
    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(dx))

    ! Interleaved batch, QR algorithm
    call hipCheck(hipMalloc(ddl, m*istride*es))
    call hipCheck(hipMalloc(dd, m*istride*es))
    call hipCheck(hipMalloc(ddu, m*istride*es))
    call hipCheck(hipMalloc(dx, m*istride*es))
    call hipCheck(hipMemcpy(ddl, c_loc(idl(1)), m*istride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(id(1)), m*istride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(idu(1)), m*istride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dx, c_loc(ix(1)), m*istride*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_sgtsv_interleaved_batch_buffer_size(handle, rocsparse_gtsv_interleaved_alg_qr, m, &
         ddl, dd, ddu, dx, bc, istride, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_sgtsv_interleaved_batch(handle, rocsparse_gtsv_interleaved_alg_qr, m, &
         ddl, dd, ddu, dx, bc, istride, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(ix(1)), dx, m*istride*es, hipMemcpyDeviceToHost))
    do k = 1, m*istride
      call check("rocsparse_sgtsv_interleaved_batch", k, &
           real(abs(ix(k) - ixe(k)) / max(1.0_wp, abs(ixe(k))), c_double), tol)
    end do
    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(dx))
  end subroutine run_s

  ! dgtsv_no_pivot_strided_batch and dgtsv_interleaved_batch with their buffer size queries.
  subroutine run_d(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_double
    integer(c_int), parameter :: m = 4, bc = 2, sstride = 5, istride = 2
    integer(c_size_t), parameter :: es = 8
    real(c_double), parameter :: tol = 1.0d-10
    ! Strided layout: entry r of system b at index b*sstride + r (sstride >= m).
    real(wp), target :: sdl(sstride*bc), sd(sstride*bc), sdu(sstride*bc), sx(sstride*bc), sxe(sstride*bc)
    ! Interleaved layout: entry r of system b at index (r-1)*istride + b + 1 (istride >= bc).
    real(wp), target :: idl(m*istride), id(m*istride), idu(m*istride), ix(m*istride), ixe(m*istride)
    real(wp) :: xs(m)
    type(c_ptr) :: ddl = c_null_ptr, dd = c_null_ptr, ddu = c_null_ptr, dx = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: b, r, k

    ! System b: d = 4+b (+i), dl = -1, du = 1 (+i), known solution x(r) = r+b (+(r-b)i)
    sdl = real(0, wp)
    sd = real(1, wp)
    sdu = real(0, wp)
    sx = real(0, wp)
    sxe = real(0, wp)
    idl = real(0, wp)
    id = real(1, wp)
    idu = real(0, wp)
    ix = real(0, wp)
    ixe = real(0, wp)
    do b = 0, bc - 1
      do r = 1, m
        xs(r) = real(r + b, wp)
      end do
      do r = 1, m
        k = b*sstride + r
        sd(k) = real(4 + b, wp)
        if (r > 1) sdl(k) = real(-1, wp)
        if (r < m) sdu(k) = real(1, wp)
        sxe(k) = xs(r)
        sx(k) = sd(k)*xs(r)
        if (r > 1) sx(k) = sx(k) + sdl(k)*xs(r-1)
        if (r < m) sx(k) = sx(k) + sdu(k)*xs(r+1)
        k = (r-1)*istride + b + 1
        id(k) = sd(b*sstride + r)
        idl(k) = sdl(b*sstride + r)
        idu(k) = sdu(b*sstride + r)
        ixe(k) = sxe(b*sstride + r)
        ix(k) = sx(b*sstride + r)
      end do
    end do

    ! Strided batch, no pivoting
    call hipCheck(hipMalloc(ddl, sstride*bc*es))
    call hipCheck(hipMalloc(dd, sstride*bc*es))
    call hipCheck(hipMalloc(ddu, sstride*bc*es))
    call hipCheck(hipMalloc(dx, sstride*bc*es))
    call hipCheck(hipMemcpy(ddl, c_loc(sdl(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(sd(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(sdu(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dx, c_loc(sx(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dgtsv_no_pivot_strided_batch_buffer_size(handle, m, ddl, dd, ddu, dx, bc, sstride, &
         c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_dgtsv_no_pivot_strided_batch(handle, m, ddl, dd, ddu, dx, bc, sstride, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(sx(1)), dx, sstride*bc*es, hipMemcpyDeviceToHost))
    do b = 0, bc - 1
      do r = 1, m
        k = b*sstride + r
        call check("rocsparse_dgtsv_no_pivot_strided_batch", k, &
             real(abs(sx(k) - sxe(k)) / max(1.0_wp, abs(sxe(k))), c_double), tol)
      end do
    end do
    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(dx))

    ! Interleaved batch, QR algorithm
    call hipCheck(hipMalloc(ddl, m*istride*es))
    call hipCheck(hipMalloc(dd, m*istride*es))
    call hipCheck(hipMalloc(ddu, m*istride*es))
    call hipCheck(hipMalloc(dx, m*istride*es))
    call hipCheck(hipMemcpy(ddl, c_loc(idl(1)), m*istride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(id(1)), m*istride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(idu(1)), m*istride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dx, c_loc(ix(1)), m*istride*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dgtsv_interleaved_batch_buffer_size(handle, rocsparse_gtsv_interleaved_alg_qr, m, &
         ddl, dd, ddu, dx, bc, istride, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_dgtsv_interleaved_batch(handle, rocsparse_gtsv_interleaved_alg_qr, m, &
         ddl, dd, ddu, dx, bc, istride, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(ix(1)), dx, m*istride*es, hipMemcpyDeviceToHost))
    do k = 1, m*istride
      call check("rocsparse_dgtsv_interleaved_batch", k, &
           real(abs(ix(k) - ixe(k)) / max(1.0_wp, abs(ixe(k))), c_double), tol)
    end do
    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(dx))
  end subroutine run_d

  ! cgtsv_no_pivot_strided_batch and cgtsv_interleaved_batch with their buffer size queries.
  subroutine run_c(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_float
    integer(c_int), parameter :: m = 4, bc = 2, sstride = 5, istride = 2
    integer(c_size_t), parameter :: es = 8
    real(c_double), parameter :: tol = 1.0d-4
    ! Strided layout: entry r of system b at index b*sstride + r (sstride >= m).
    complex(wp), target :: sdl(sstride*bc), sd(sstride*bc), sdu(sstride*bc), sx(sstride*bc), sxe(sstride*bc)
    ! Interleaved layout: entry r of system b at index (r-1)*istride + b + 1 (istride >= bc).
    complex(wp), target :: idl(m*istride), id(m*istride), idu(m*istride), ix(m*istride), ixe(m*istride)
    complex(wp) :: xs(m)
    type(c_ptr) :: ddl = c_null_ptr, dd = c_null_ptr, ddu = c_null_ptr, dx = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: b, r, k

    ! System b: d = 4+b (+i), dl = -1, du = 1 (+i), known solution x(r) = r+b (+(r-b)i)
    sdl = cmplx(0, 0, wp)
    sd = cmplx(1, 0, wp)
    sdu = cmplx(0, 0, wp)
    sx = cmplx(0, 0, wp)
    sxe = cmplx(0, 0, wp)
    idl = cmplx(0, 0, wp)
    id = cmplx(1, 0, wp)
    idu = cmplx(0, 0, wp)
    ix = cmplx(0, 0, wp)
    ixe = cmplx(0, 0, wp)
    do b = 0, bc - 1
      do r = 1, m
        xs(r) = cmplx(r + b, r - b, wp)
      end do
      do r = 1, m
        k = b*sstride + r
        sd(k) = cmplx(4 + b, 1, wp)
        if (r > 1) sdl(k) = cmplx(-1, 0, wp)
        if (r < m) sdu(k) = cmplx(1, 1, wp)
        sxe(k) = xs(r)
        sx(k) = sd(k)*xs(r)
        if (r > 1) sx(k) = sx(k) + sdl(k)*xs(r-1)
        if (r < m) sx(k) = sx(k) + sdu(k)*xs(r+1)
        k = (r-1)*istride + b + 1
        id(k) = sd(b*sstride + r)
        idl(k) = sdl(b*sstride + r)
        idu(k) = sdu(b*sstride + r)
        ixe(k) = sxe(b*sstride + r)
        ix(k) = sx(b*sstride + r)
      end do
    end do

    ! Strided batch, no pivoting
    call hipCheck(hipMalloc(ddl, sstride*bc*es))
    call hipCheck(hipMalloc(dd, sstride*bc*es))
    call hipCheck(hipMalloc(ddu, sstride*bc*es))
    call hipCheck(hipMalloc(dx, sstride*bc*es))
    call hipCheck(hipMemcpy(ddl, c_loc(sdl(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(sd(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(sdu(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dx, c_loc(sx(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_cgtsv_no_pivot_strided_batch_buffer_size(handle, m, ddl, dd, ddu, dx, bc, sstride, &
         c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_cgtsv_no_pivot_strided_batch(handle, m, ddl, dd, ddu, dx, bc, sstride, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(sx(1)), dx, sstride*bc*es, hipMemcpyDeviceToHost))
    do b = 0, bc - 1
      do r = 1, m
        k = b*sstride + r
        call check("rocsparse_cgtsv_no_pivot_strided_batch", k, &
             real(abs(sx(k) - sxe(k)) / max(1.0_wp, abs(sxe(k))), c_double), tol)
      end do
    end do
    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(dx))

    ! Interleaved batch, QR algorithm
    call hipCheck(hipMalloc(ddl, m*istride*es))
    call hipCheck(hipMalloc(dd, m*istride*es))
    call hipCheck(hipMalloc(ddu, m*istride*es))
    call hipCheck(hipMalloc(dx, m*istride*es))
    call hipCheck(hipMemcpy(ddl, c_loc(idl(1)), m*istride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(id(1)), m*istride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(idu(1)), m*istride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dx, c_loc(ix(1)), m*istride*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_cgtsv_interleaved_batch_buffer_size(handle, rocsparse_gtsv_interleaved_alg_qr, m, &
         ddl, dd, ddu, dx, bc, istride, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_cgtsv_interleaved_batch(handle, rocsparse_gtsv_interleaved_alg_qr, m, &
         ddl, dd, ddu, dx, bc, istride, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(ix(1)), dx, m*istride*es, hipMemcpyDeviceToHost))
    do k = 1, m*istride
      call check("rocsparse_cgtsv_interleaved_batch", k, &
           real(abs(ix(k) - ixe(k)) / max(1.0_wp, abs(ixe(k))), c_double), tol)
    end do
    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(dx))
  end subroutine run_c

  ! zgtsv_no_pivot_strided_batch and zgtsv_interleaved_batch with their buffer size queries.
  subroutine run_z(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_double
    integer(c_int), parameter :: m = 4, bc = 2, sstride = 5, istride = 2
    integer(c_size_t), parameter :: es = 16
    real(c_double), parameter :: tol = 1.0d-10
    ! Strided layout: entry r of system b at index b*sstride + r (sstride >= m).
    complex(wp), target :: sdl(sstride*bc), sd(sstride*bc), sdu(sstride*bc), sx(sstride*bc), sxe(sstride*bc)
    ! Interleaved layout: entry r of system b at index (r-1)*istride + b + 1 (istride >= bc).
    complex(wp), target :: idl(m*istride), id(m*istride), idu(m*istride), ix(m*istride), ixe(m*istride)
    complex(wp) :: xs(m)
    type(c_ptr) :: ddl = c_null_ptr, dd = c_null_ptr, ddu = c_null_ptr, dx = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: b, r, k

    ! System b: d = 4+b (+i), dl = -1, du = 1 (+i), known solution x(r) = r+b (+(r-b)i)
    sdl = cmplx(0, 0, wp)
    sd = cmplx(1, 0, wp)
    sdu = cmplx(0, 0, wp)
    sx = cmplx(0, 0, wp)
    sxe = cmplx(0, 0, wp)
    idl = cmplx(0, 0, wp)
    id = cmplx(1, 0, wp)
    idu = cmplx(0, 0, wp)
    ix = cmplx(0, 0, wp)
    ixe = cmplx(0, 0, wp)
    do b = 0, bc - 1
      do r = 1, m
        xs(r) = cmplx(r + b, r - b, wp)
      end do
      do r = 1, m
        k = b*sstride + r
        sd(k) = cmplx(4 + b, 1, wp)
        if (r > 1) sdl(k) = cmplx(-1, 0, wp)
        if (r < m) sdu(k) = cmplx(1, 1, wp)
        sxe(k) = xs(r)
        sx(k) = sd(k)*xs(r)
        if (r > 1) sx(k) = sx(k) + sdl(k)*xs(r-1)
        if (r < m) sx(k) = sx(k) + sdu(k)*xs(r+1)
        k = (r-1)*istride + b + 1
        id(k) = sd(b*sstride + r)
        idl(k) = sdl(b*sstride + r)
        idu(k) = sdu(b*sstride + r)
        ixe(k) = sxe(b*sstride + r)
        ix(k) = sx(b*sstride + r)
      end do
    end do

    ! Strided batch, no pivoting
    call hipCheck(hipMalloc(ddl, sstride*bc*es))
    call hipCheck(hipMalloc(dd, sstride*bc*es))
    call hipCheck(hipMalloc(ddu, sstride*bc*es))
    call hipCheck(hipMalloc(dx, sstride*bc*es))
    call hipCheck(hipMemcpy(ddl, c_loc(sdl(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(sd(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(sdu(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dx, c_loc(sx(1)), sstride*bc*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zgtsv_no_pivot_strided_batch_buffer_size(handle, m, ddl, dd, ddu, dx, bc, sstride, &
         c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_zgtsv_no_pivot_strided_batch(handle, m, ddl, dd, ddu, dx, bc, sstride, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(sx(1)), dx, sstride*bc*es, hipMemcpyDeviceToHost))
    do b = 0, bc - 1
      do r = 1, m
        k = b*sstride + r
        call check("rocsparse_zgtsv_no_pivot_strided_batch", k, &
             real(abs(sx(k) - sxe(k)) / max(1.0_wp, abs(sxe(k))), c_double), tol)
      end do
    end do
    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(dx))

    ! Interleaved batch, QR algorithm
    call hipCheck(hipMalloc(ddl, m*istride*es))
    call hipCheck(hipMalloc(dd, m*istride*es))
    call hipCheck(hipMalloc(ddu, m*istride*es))
    call hipCheck(hipMalloc(dx, m*istride*es))
    call hipCheck(hipMemcpy(ddl, c_loc(idl(1)), m*istride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(id(1)), m*istride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(idu(1)), m*istride*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dx, c_loc(ix(1)), m*istride*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zgtsv_interleaved_batch_buffer_size(handle, rocsparse_gtsv_interleaved_alg_qr, m, &
         ddl, dd, ddu, dx, bc, istride, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_zgtsv_interleaved_batch(handle, rocsparse_gtsv_interleaved_alg_qr, m, &
         ddl, dd, ddu, dx, bc, istride, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(ix(1)), dx, m*istride*es, hipMemcpyDeviceToHost))
    do k = 1, m*istride
      call check("rocsparse_zgtsv_interleaved_batch", k, &
           real(abs(ix(k) - ixe(k)) / max(1.0_wp, abs(ixe(k))), c_double), tol)
    end do
    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(dx))
  end subroutine run_z

end program rocsparse_gtsv_batch_variants
