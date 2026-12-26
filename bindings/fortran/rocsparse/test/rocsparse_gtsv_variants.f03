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
! rocSPARSE tridiagonal solvers in every precision (Fortran 2003)
!
! For s, d, c and z: solves T*X = B with rocsparse_Xgtsv (pivoting) and
! rocsparse_Xgtsv_no_pivot, each after its buffer size query, for a 4x4
! diagonally dominant tridiagonal T (d = 4+i, dl = -1, du = 1+i; the real
! precisions drop the imaginary parts) and two right-hand sides stored with
! ldb = 5 > m. B is built on the host as T*X for a known X with small integer
! entries, and both solutions are checked against X.
!!!!!!!!!!!!!!

program rocsparse_gtsv_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  type(c_ptr) :: handle = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_gtsv_variants' (Fortran 2003 interfaces) - "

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

  ! sgtsv and sgtsv_no_pivot with their buffer size queries on the same system.
  subroutine run_s(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_float
    integer(c_int), parameter :: m = 4, n = 2, ldb = 5
    integer(c_size_t), parameter :: es = 4
    real(c_double), parameter :: tol = 1.0d-4
    real(wp), target :: hdl(m), hd(m), hdu(m), hB0(ldb*n), hB(ldb*n), hX(ldb*n)
    type(c_ptr) :: ddl = c_null_ptr, dd = c_null_ptr, ddu = c_null_ptr, dB = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: i, j, r

    ! Diagonally dominant tridiagonal T, known solution X, right-hand side B = T*X
    hd = real(4, wp)
    hdl = real(-1, wp)
    hdu = real(1, wp)
    hdl(1) = real(0, wp)
    hdu(m) = real(0, wp)
    hX = real(0, wp)
    hB0 = real(0, wp)
    do j = 1, n
      do r = 1, m
        hX(r + (j-1)*ldb) = real(r + j, wp)
      end do
      do r = 1, m
        i = r + (j-1)*ldb
        hB0(i) = hd(r)*hX(i)
        if (r > 1) hB0(i) = hB0(i) + hdl(r)*hX(i-1)
        if (r < m) hB0(i) = hB0(i) + hdu(r)*hX(i+1)
      end do
    end do

    call hipCheck(hipMalloc(ddl, m*es))
    call hipCheck(hipMalloc(dd, m*es))
    call hipCheck(hipMalloc(ddu, m*es))
    call hipCheck(hipMalloc(dB, ldb*n*es))
    call hipCheck(hipMemcpy(ddl, c_loc(hdl(1)), m*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(hd(1)), m*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(hdu(1)), m*es, hipMemcpyHostToDevice))

    ! Solve with pivoting
    call hipCheck(hipMemcpy(dB, c_loc(hB0(1)), ldb*n*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_sgtsv_buffer_size(handle, m, n, ddl, dd, ddu, dB, ldb, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_sgtsv(handle, m, n, ddl, dd, ddu, dB, ldb, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, ldb*n*es, hipMemcpyDeviceToHost))
    call hipCheck(hipFree(dbuf))
    do j = 1, n
      do r = 1, m
        i = r + (j-1)*ldb
        call check("rocsparse_sgtsv", i, real(abs(hB(i) - hX(i)) / max(1.0_wp, abs(hX(i))), c_double), tol)
      end do
    end do

    ! Solve without pivoting
    call hipCheck(hipMemcpy(dB, c_loc(hB0(1)), ldb*n*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_sgtsv_no_pivot_buffer_size(handle, m, n, ddl, dd, ddu, dB, ldb, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_sgtsv_no_pivot(handle, m, n, ddl, dd, ddu, dB, ldb, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, ldb*n*es, hipMemcpyDeviceToHost))
    call hipCheck(hipFree(dbuf))
    do j = 1, n
      do r = 1, m
        i = r + (j-1)*ldb
        call check("rocsparse_sgtsv_no_pivot", i, real(abs(hB(i) - hX(i)) / max(1.0_wp, abs(hX(i))), c_double), tol)
      end do
    end do

    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(dB))
  end subroutine run_s

  ! dgtsv and dgtsv_no_pivot with their buffer size queries on the same system.
  subroutine run_d(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_double
    integer(c_int), parameter :: m = 4, n = 2, ldb = 5
    integer(c_size_t), parameter :: es = 8
    real(c_double), parameter :: tol = 1.0d-10
    real(wp), target :: hdl(m), hd(m), hdu(m), hB0(ldb*n), hB(ldb*n), hX(ldb*n)
    type(c_ptr) :: ddl = c_null_ptr, dd = c_null_ptr, ddu = c_null_ptr, dB = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: i, j, r

    ! Diagonally dominant tridiagonal T, known solution X, right-hand side B = T*X
    hd = real(4, wp)
    hdl = real(-1, wp)
    hdu = real(1, wp)
    hdl(1) = real(0, wp)
    hdu(m) = real(0, wp)
    hX = real(0, wp)
    hB0 = real(0, wp)
    do j = 1, n
      do r = 1, m
        hX(r + (j-1)*ldb) = real(r + j, wp)
      end do
      do r = 1, m
        i = r + (j-1)*ldb
        hB0(i) = hd(r)*hX(i)
        if (r > 1) hB0(i) = hB0(i) + hdl(r)*hX(i-1)
        if (r < m) hB0(i) = hB0(i) + hdu(r)*hX(i+1)
      end do
    end do

    call hipCheck(hipMalloc(ddl, m*es))
    call hipCheck(hipMalloc(dd, m*es))
    call hipCheck(hipMalloc(ddu, m*es))
    call hipCheck(hipMalloc(dB, ldb*n*es))
    call hipCheck(hipMemcpy(ddl, c_loc(hdl(1)), m*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(hd(1)), m*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(hdu(1)), m*es, hipMemcpyHostToDevice))

    ! Solve with pivoting
    call hipCheck(hipMemcpy(dB, c_loc(hB0(1)), ldb*n*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dgtsv_buffer_size(handle, m, n, ddl, dd, ddu, dB, ldb, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_dgtsv(handle, m, n, ddl, dd, ddu, dB, ldb, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, ldb*n*es, hipMemcpyDeviceToHost))
    call hipCheck(hipFree(dbuf))
    do j = 1, n
      do r = 1, m
        i = r + (j-1)*ldb
        call check("rocsparse_dgtsv", i, real(abs(hB(i) - hX(i)) / max(1.0_wp, abs(hX(i))), c_double), tol)
      end do
    end do

    ! Solve without pivoting
    call hipCheck(hipMemcpy(dB, c_loc(hB0(1)), ldb*n*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dgtsv_no_pivot_buffer_size(handle, m, n, ddl, dd, ddu, dB, ldb, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_dgtsv_no_pivot(handle, m, n, ddl, dd, ddu, dB, ldb, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, ldb*n*es, hipMemcpyDeviceToHost))
    call hipCheck(hipFree(dbuf))
    do j = 1, n
      do r = 1, m
        i = r + (j-1)*ldb
        call check("rocsparse_dgtsv_no_pivot", i, real(abs(hB(i) - hX(i)) / max(1.0_wp, abs(hX(i))), c_double), tol)
      end do
    end do

    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(dB))
  end subroutine run_d

  ! cgtsv and cgtsv_no_pivot with their buffer size queries on the same system.
  subroutine run_c(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_float
    integer(c_int), parameter :: m = 4, n = 2, ldb = 5
    integer(c_size_t), parameter :: es = 8
    real(c_double), parameter :: tol = 1.0d-4
    complex(wp), target :: hdl(m), hd(m), hdu(m), hB0(ldb*n), hB(ldb*n), hX(ldb*n)
    type(c_ptr) :: ddl = c_null_ptr, dd = c_null_ptr, ddu = c_null_ptr, dB = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: i, j, r

    ! Diagonally dominant tridiagonal T, known solution X, right-hand side B = T*X
    hd = cmplx(4, 1, wp)
    hdl = cmplx(-1, 0, wp)
    hdu = cmplx(1, 1, wp)
    hdl(1) = cmplx(0, 0, wp)
    hdu(m) = cmplx(0, 0, wp)
    hX = cmplx(0, 0, wp)
    hB0 = cmplx(0, 0, wp)
    do j = 1, n
      do r = 1, m
        hX(r + (j-1)*ldb) = cmplx(r + j, r - j, wp)
      end do
      do r = 1, m
        i = r + (j-1)*ldb
        hB0(i) = hd(r)*hX(i)
        if (r > 1) hB0(i) = hB0(i) + hdl(r)*hX(i-1)
        if (r < m) hB0(i) = hB0(i) + hdu(r)*hX(i+1)
      end do
    end do

    call hipCheck(hipMalloc(ddl, m*es))
    call hipCheck(hipMalloc(dd, m*es))
    call hipCheck(hipMalloc(ddu, m*es))
    call hipCheck(hipMalloc(dB, ldb*n*es))
    call hipCheck(hipMemcpy(ddl, c_loc(hdl(1)), m*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(hd(1)), m*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(hdu(1)), m*es, hipMemcpyHostToDevice))

    ! Solve with pivoting
    call hipCheck(hipMemcpy(dB, c_loc(hB0(1)), ldb*n*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_cgtsv_buffer_size(handle, m, n, ddl, dd, ddu, dB, ldb, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_cgtsv(handle, m, n, ddl, dd, ddu, dB, ldb, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, ldb*n*es, hipMemcpyDeviceToHost))
    call hipCheck(hipFree(dbuf))
    do j = 1, n
      do r = 1, m
        i = r + (j-1)*ldb
        call check("rocsparse_cgtsv", i, real(abs(hB(i) - hX(i)) / max(1.0_wp, abs(hX(i))), c_double), tol)
      end do
    end do

    ! Solve without pivoting
    call hipCheck(hipMemcpy(dB, c_loc(hB0(1)), ldb*n*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_cgtsv_no_pivot_buffer_size(handle, m, n, ddl, dd, ddu, dB, ldb, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_cgtsv_no_pivot(handle, m, n, ddl, dd, ddu, dB, ldb, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, ldb*n*es, hipMemcpyDeviceToHost))
    call hipCheck(hipFree(dbuf))
    do j = 1, n
      do r = 1, m
        i = r + (j-1)*ldb
        call check("rocsparse_cgtsv_no_pivot", i, real(abs(hB(i) - hX(i)) / max(1.0_wp, abs(hX(i))), c_double), tol)
      end do
    end do

    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(dB))
  end subroutine run_c

  ! zgtsv and zgtsv_no_pivot with their buffer size queries on the same system.
  subroutine run_z(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_double
    integer(c_int), parameter :: m = 4, n = 2, ldb = 5
    integer(c_size_t), parameter :: es = 16
    real(c_double), parameter :: tol = 1.0d-10
    complex(wp), target :: hdl(m), hd(m), hdu(m), hB0(ldb*n), hB(ldb*n), hX(ldb*n)
    type(c_ptr) :: ddl = c_null_ptr, dd = c_null_ptr, ddu = c_null_ptr, dB = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: i, j, r

    ! Diagonally dominant tridiagonal T, known solution X, right-hand side B = T*X
    hd = cmplx(4, 1, wp)
    hdl = cmplx(-1, 0, wp)
    hdu = cmplx(1, 1, wp)
    hdl(1) = cmplx(0, 0, wp)
    hdu(m) = cmplx(0, 0, wp)
    hX = cmplx(0, 0, wp)
    hB0 = cmplx(0, 0, wp)
    do j = 1, n
      do r = 1, m
        hX(r + (j-1)*ldb) = cmplx(r + j, r - j, wp)
      end do
      do r = 1, m
        i = r + (j-1)*ldb
        hB0(i) = hd(r)*hX(i)
        if (r > 1) hB0(i) = hB0(i) + hdl(r)*hX(i-1)
        if (r < m) hB0(i) = hB0(i) + hdu(r)*hX(i+1)
      end do
    end do

    call hipCheck(hipMalloc(ddl, m*es))
    call hipCheck(hipMalloc(dd, m*es))
    call hipCheck(hipMalloc(ddu, m*es))
    call hipCheck(hipMalloc(dB, ldb*n*es))
    call hipCheck(hipMemcpy(ddl, c_loc(hdl(1)), m*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dd, c_loc(hd(1)), m*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(ddu, c_loc(hdu(1)), m*es, hipMemcpyHostToDevice))

    ! Solve with pivoting
    call hipCheck(hipMemcpy(dB, c_loc(hB0(1)), ldb*n*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zgtsv_buffer_size(handle, m, n, ddl, dd, ddu, dB, ldb, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_zgtsv(handle, m, n, ddl, dd, ddu, dB, ldb, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, ldb*n*es, hipMemcpyDeviceToHost))
    call hipCheck(hipFree(dbuf))
    do j = 1, n
      do r = 1, m
        i = r + (j-1)*ldb
        call check("rocsparse_zgtsv", i, real(abs(hB(i) - hX(i)) / max(1.0_wp, abs(hX(i))), c_double), tol)
      end do
    end do

    ! Solve without pivoting
    call hipCheck(hipMemcpy(dB, c_loc(hB0(1)), ldb*n*es, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zgtsv_no_pivot_buffer_size(handle, m, n, ddl, dd, ddu, dB, ldb, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_zgtsv_no_pivot(handle, m, n, ddl, dd, ddu, dB, ldb, dbuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, ldb*n*es, hipMemcpyDeviceToHost))
    call hipCheck(hipFree(dbuf))
    do j = 1, n
      do r = 1, m
        i = r + (j-1)*ldb
        call check("rocsparse_zgtsv_no_pivot", i, real(abs(hB(i) - hX(i)) / max(1.0_wp, abs(hX(i))), c_double), tol)
      end do
    end do

    call hipCheck(hipFree(ddl))
    call hipCheck(hipFree(dd))
    call hipCheck(hipFree(ddu))
    call hipCheck(hipFree(dB))
  end subroutine run_z

end program rocsparse_gtsv_variants
