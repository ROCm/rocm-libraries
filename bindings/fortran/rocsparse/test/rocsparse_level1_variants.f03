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
! rocSPARSE legacy level 1 routines in every precision (Fortran 2003)
!
! Sparse vector x with nnz = 3 entries at indices 0, 2, 4 of a dense vector y
! of size 5. Each routine runs on a fresh copy of x and y and its result is
! checked on the host:
!   axpyi  y(ind) = y(ind) + alpha*x       (s, d, c, z)
!   doti   sum x*y(ind)                    (s, c, z; d has its own test)
!   dotci  sum conjg(x)*y(ind)             (c, z)
!   gthrz  x = y(ind), then y(ind) = 0     (s, d, c, z)
!   roti   Givens rotation with c=0, s=1   (s, d)
!   isctr  y(ind) = x for integers
! Real data: x = (1,2,3), y = (1,2,3,4,5), alpha = 2.
! Complex data: x = (1+i, 2, i), y(k) = k+i, alpha = i.
!!!!!!!!!!!!!!

program rocsparse_level1_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: n = 5, nnz = 3
  integer(c_int), target :: h_ind(3) = (/0, 2, 4/)
  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: d_ind = c_null_ptr, d_x = c_null_ptr, d_y = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_level1_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call hipCheck(hipMalloc(d_ind, int(nnz, c_size_t) * 4))
  ! Large enough for n double complex values.
  call hipCheck(hipMalloc(d_x, int(n, c_size_t) * 16))
  call hipCheck(hipMalloc(d_y, int(n, c_size_t) * 16))
  call hipCheck(hipMemcpy(d_ind, c_loc(h_ind(1)), int(nnz, c_size_t) * 4, hipMemcpyHostToDevice))

  call test_single()
  call test_double()
  call test_single_complex()
  call test_double_complex()
  call test_isctr()

  call hipCheck(hipFree(d_y))
  call hipCheck(hipFree(d_x))
  call hipCheck(hipFree(d_ind))
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  write(*,*) "PASSED!"

contains

  subroutine fail(what, i)
    character(*), intent(in) :: what
    integer, intent(in) :: i

    write(*,*) "FAILED! ", what, " entry ", i
    call exit(1)
  end subroutine fail

  ! Copies x (nnz entries) and y (n entries) of es bytes each to the device.
  subroutine upload(px, py, es)
    type(c_ptr), value :: px, py
    integer(c_size_t), value :: es

    call hipCheck(hipMemcpy(d_x, px, int(nnz, c_size_t) * es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(d_y, py, int(n, c_size_t) * es, hipMemcpyHostToDevice))
  end subroutine upload

  ! Waits for the device and copies x and y back.
  subroutine download(px, py, es)
    type(c_ptr), value :: px, py
    integer(c_size_t), value :: es

    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(px, d_x, int(nnz, c_size_t) * es, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(py, d_y, int(n, c_size_t) * es, hipMemcpyDeviceToHost))
  end subroutine download

  subroutine test_single()
    real(c_float), target :: x(3), y(5), alpha, c, s, res
    real(c_float) :: ey(5), ex(3)
    integer :: i

    ! axpyi
    x = (/1.0, 2.0, 3.0/)
    y = (/1.0, 2.0, 3.0, 4.0, 5.0/)
    call upload(c_loc(x(1)), c_loc(y(1)), 4_c_size_t)
    alpha = 2.0
    call rocsparseCheck(rocsparse_saxpyi(handle, nnz, c_loc(alpha), d_x, d_ind, d_y, rocsparse_index_base_zero))
    call download(c_loc(x(1)), c_loc(y(1)), 4_c_size_t)
    ey = (/3.0, 2.0, 7.0, 4.0, 11.0/)
    do i = 1, n
      if (abs(y(i) - ey(i)) > 1.0e-5) call fail("rocsparse_saxpyi", i)
    end do

    ! doti
    x = (/1.0, 2.0, 3.0/)
    y = (/1.0, 2.0, 3.0, 4.0, 5.0/)
    call upload(c_loc(x(1)), c_loc(y(1)), 4_c_size_t)
    res = 0.0
    call rocsparseCheck(rocsparse_sdoti(handle, nnz, d_x, d_ind, d_y, c_loc(res), rocsparse_index_base_zero))
    call hipCheck(hipDeviceSynchronize())
    if (abs(res - 22.0) > 1.0e-4) call fail("rocsparse_sdoti", 1)

    ! gthrz
    x = (/1.0, 2.0, 3.0/)
    y = (/1.0, 2.0, 3.0, 4.0, 5.0/)
    call upload(c_loc(x(1)), c_loc(y(1)), 4_c_size_t)
    call rocsparseCheck(rocsparse_sgthrz(handle, nnz, d_y, d_x, d_ind, rocsparse_index_base_zero))
    call download(c_loc(x(1)), c_loc(y(1)), 4_c_size_t)
    ex = (/1.0, 3.0, 5.0/)
    ey = (/0.0, 2.0, 0.0, 4.0, 0.0/)
    do i = 1, nnz
      if (abs(x(i) - ex(i)) > 1.0e-5) call fail("rocsparse_sgthrz x", i)
    end do
    do i = 1, n
      if (abs(y(i) - ey(i)) > 1.0e-5) call fail("rocsparse_sgthrz y", i)
    end do

    ! roti: x = y(ind), y(ind) = -x
    x = (/1.0, 2.0, 3.0/)
    y = (/1.0, 2.0, 3.0, 4.0, 5.0/)
    call upload(c_loc(x(1)), c_loc(y(1)), 4_c_size_t)
    c = 0.0
    s = 1.0
    call rocsparseCheck(rocsparse_sroti(handle, nnz, d_x, d_ind, d_y, c_loc(c), c_loc(s), rocsparse_index_base_zero))
    call download(c_loc(x(1)), c_loc(y(1)), 4_c_size_t)
    ex = (/1.0, 3.0, 5.0/)
    ey = (/-1.0, 2.0, -2.0, 4.0, -3.0/)
    do i = 1, nnz
      if (abs(x(i) - ex(i)) > 1.0e-5) call fail("rocsparse_sroti x", i)
    end do
    do i = 1, n
      if (abs(y(i) - ey(i)) > 1.0e-5) call fail("rocsparse_sroti y", i)
    end do

  end subroutine test_single

  subroutine test_double()
    real(c_double), target :: x(3), y(5), alpha, c, s
    real(c_double) :: ey(5), ex(3)
    integer :: i

    ! axpyi
    x = (/1.0d0, 2.0d0, 3.0d0/)
    y = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0/)
    call upload(c_loc(x(1)), c_loc(y(1)), 8_c_size_t)
    alpha = 2.0d0
    call rocsparseCheck(rocsparse_daxpyi(handle, nnz, c_loc(alpha), d_x, d_ind, d_y, rocsparse_index_base_zero))
    call download(c_loc(x(1)), c_loc(y(1)), 8_c_size_t)
    ey = (/3.0d0, 2.0d0, 7.0d0, 4.0d0, 11.0d0/)
    do i = 1, n
      if (abs(y(i) - ey(i)) > 1.0d-12) call fail("rocsparse_daxpyi", i)
    end do

    ! gthrz
    x = (/1.0d0, 2.0d0, 3.0d0/)
    y = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0/)
    call upload(c_loc(x(1)), c_loc(y(1)), 8_c_size_t)
    call rocsparseCheck(rocsparse_dgthrz(handle, nnz, d_y, d_x, d_ind, rocsparse_index_base_zero))
    call download(c_loc(x(1)), c_loc(y(1)), 8_c_size_t)
    ex = (/1.0d0, 3.0d0, 5.0d0/)
    ey = (/0.0d0, 2.0d0, 0.0d0, 4.0d0, 0.0d0/)
    do i = 1, nnz
      if (abs(x(i) - ex(i)) > 1.0d-12) call fail("rocsparse_dgthrz x", i)
    end do
    do i = 1, n
      if (abs(y(i) - ey(i)) > 1.0d-12) call fail("rocsparse_dgthrz y", i)
    end do

    ! roti
    x = (/1.0d0, 2.0d0, 3.0d0/)
    y = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0/)
    call upload(c_loc(x(1)), c_loc(y(1)), 8_c_size_t)
    c = 0.0d0
    s = 1.0d0
    call rocsparseCheck(rocsparse_droti(handle, nnz, d_x, d_ind, d_y, c_loc(c), c_loc(s), rocsparse_index_base_zero))
    call download(c_loc(x(1)), c_loc(y(1)), 8_c_size_t)
    ex = (/1.0d0, 3.0d0, 5.0d0/)
    ey = (/-1.0d0, 2.0d0, -2.0d0, 4.0d0, -3.0d0/)
    do i = 1, nnz
      if (abs(x(i) - ex(i)) > 1.0d-12) call fail("rocsparse_droti x", i)
    end do
    do i = 1, n
      if (abs(y(i) - ey(i)) > 1.0d-12) call fail("rocsparse_droti y", i)
    end do

  end subroutine test_double

  subroutine test_single_complex()
    complex(c_float_complex), target :: x(3), y(5), alpha, res
    complex(c_float_complex) :: ey(5), ex(3)
    integer :: i

    ! axpyi with alpha = i: alpha*x = (-1+i, 2i, -1)
    x = (/(1.0, 1.0), (2.0, 0.0), (0.0, 1.0)/)
    y = (/(1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0), (5.0, 1.0)/)
    call upload(c_loc(x(1)), c_loc(y(1)), 8_c_size_t)
    alpha = (0.0, 1.0)
    call rocsparseCheck(rocsparse_caxpyi(handle, nnz, c_loc(alpha), d_x, d_ind, d_y, rocsparse_index_base_zero))
    call download(c_loc(x(1)), c_loc(y(1)), 8_c_size_t)
    ey = (/(0.0, 2.0), (2.0, 1.0), (3.0, 3.0), (4.0, 1.0), (4.0, 1.0)/)
    do i = 1, n
      if (abs(y(i) - ey(i)) > 1.0e-5) call fail("rocsparse_caxpyi", i)
    end do

    ! doti: (1+i)(1+i) + 2(3+i) + i(5+i) = 5+9i
    x = (/(1.0, 1.0), (2.0, 0.0), (0.0, 1.0)/)
    y = (/(1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0), (5.0, 1.0)/)
    call upload(c_loc(x(1)), c_loc(y(1)), 8_c_size_t)
    res = (0.0, 0.0)
    call rocsparseCheck(rocsparse_cdoti(handle, nnz, d_x, d_ind, d_y, c_loc(res), rocsparse_index_base_zero))
    call hipCheck(hipDeviceSynchronize())
    if (abs(res - (5.0, 9.0)) > 1.0e-4) call fail("rocsparse_cdoti", 1)

    ! dotci: (1-i)(1+i) + 2(3+i) - i(5+i) = 9-3i
    x = (/(1.0, 1.0), (2.0, 0.0), (0.0, 1.0)/)
    y = (/(1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0), (5.0, 1.0)/)
    call upload(c_loc(x(1)), c_loc(y(1)), 8_c_size_t)
    res = (0.0, 0.0)
    call rocsparseCheck(rocsparse_cdotci(handle, nnz, d_x, d_ind, d_y, c_loc(res), rocsparse_index_base_zero))
    call hipCheck(hipDeviceSynchronize())
    if (abs(res - (9.0, -3.0)) > 1.0e-4) call fail("rocsparse_cdotci", 1)

    ! gthrz
    x = (/(1.0, 1.0), (2.0, 0.0), (0.0, 1.0)/)
    y = (/(1.0, 1.0), (2.0, 1.0), (3.0, 1.0), (4.0, 1.0), (5.0, 1.0)/)
    call upload(c_loc(x(1)), c_loc(y(1)), 8_c_size_t)
    call rocsparseCheck(rocsparse_cgthrz(handle, nnz, d_y, d_x, d_ind, rocsparse_index_base_zero))
    call download(c_loc(x(1)), c_loc(y(1)), 8_c_size_t)
    ex = (/(1.0, 1.0), (3.0, 1.0), (5.0, 1.0)/)
    ey = (/(0.0, 0.0), (2.0, 1.0), (0.0, 0.0), (4.0, 1.0), (0.0, 0.0)/)
    do i = 1, nnz
      if (abs(x(i) - ex(i)) > 1.0e-5) call fail("rocsparse_cgthrz x", i)
    end do
    do i = 1, n
      if (abs(y(i) - ey(i)) > 1.0e-5) call fail("rocsparse_cgthrz y", i)
    end do

  end subroutine test_single_complex

  subroutine test_double_complex()
    complex(c_double_complex), target :: x(3), y(5), alpha, res
    complex(c_double_complex) :: ey(5), ex(3)
    integer :: i

    ! axpyi with alpha = i
    x = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (0.0d0, 1.0d0)/)
    y = (/(1.0d0, 1.0d0), (2.0d0, 1.0d0), (3.0d0, 1.0d0), (4.0d0, 1.0d0), (5.0d0, 1.0d0)/)
    call upload(c_loc(x(1)), c_loc(y(1)), 16_c_size_t)
    alpha = (0.0d0, 1.0d0)
    call rocsparseCheck(rocsparse_zaxpyi(handle, nnz, c_loc(alpha), d_x, d_ind, d_y, rocsparse_index_base_zero))
    call download(c_loc(x(1)), c_loc(y(1)), 16_c_size_t)
    ey = (/(0.0d0, 2.0d0), (2.0d0, 1.0d0), (3.0d0, 3.0d0), (4.0d0, 1.0d0), (4.0d0, 1.0d0)/)
    do i = 1, n
      if (abs(y(i) - ey(i)) > 1.0d-12) call fail("rocsparse_zaxpyi", i)
    end do

    ! doti
    x = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (0.0d0, 1.0d0)/)
    y = (/(1.0d0, 1.0d0), (2.0d0, 1.0d0), (3.0d0, 1.0d0), (4.0d0, 1.0d0), (5.0d0, 1.0d0)/)
    call upload(c_loc(x(1)), c_loc(y(1)), 16_c_size_t)
    res = (0.0d0, 0.0d0)
    call rocsparseCheck(rocsparse_zdoti(handle, nnz, d_x, d_ind, d_y, c_loc(res), rocsparse_index_base_zero))
    call hipCheck(hipDeviceSynchronize())
    if (abs(res - (5.0d0, 9.0d0)) > 1.0d-12) call fail("rocsparse_zdoti", 1)

    ! dotci
    x = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (0.0d0, 1.0d0)/)
    y = (/(1.0d0, 1.0d0), (2.0d0, 1.0d0), (3.0d0, 1.0d0), (4.0d0, 1.0d0), (5.0d0, 1.0d0)/)
    call upload(c_loc(x(1)), c_loc(y(1)), 16_c_size_t)
    res = (0.0d0, 0.0d0)
    call rocsparseCheck(rocsparse_zdotci(handle, nnz, d_x, d_ind, d_y, c_loc(res), rocsparse_index_base_zero))
    call hipCheck(hipDeviceSynchronize())
    if (abs(res - (9.0d0, -3.0d0)) > 1.0d-12) call fail("rocsparse_zdotci", 1)

    ! gthrz
    x = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (0.0d0, 1.0d0)/)
    y = (/(1.0d0, 1.0d0), (2.0d0, 1.0d0), (3.0d0, 1.0d0), (4.0d0, 1.0d0), (5.0d0, 1.0d0)/)
    call upload(c_loc(x(1)), c_loc(y(1)), 16_c_size_t)
    call rocsparseCheck(rocsparse_zgthrz(handle, nnz, d_y, d_x, d_ind, rocsparse_index_base_zero))
    call download(c_loc(x(1)), c_loc(y(1)), 16_c_size_t)
    ex = (/(1.0d0, 1.0d0), (3.0d0, 1.0d0), (5.0d0, 1.0d0)/)
    ey = (/(0.0d0, 0.0d0), (2.0d0, 1.0d0), (0.0d0, 0.0d0), (4.0d0, 1.0d0), (0.0d0, 0.0d0)/)
    do i = 1, nnz
      if (abs(x(i) - ex(i)) > 1.0d-12) call fail("rocsparse_zgthrz x", i)
    end do
    do i = 1, n
      if (abs(y(i) - ey(i)) > 1.0d-12) call fail("rocsparse_zgthrz y", i)
    end do

  end subroutine test_double_complex

  subroutine test_isctr()
    integer(c_int), target :: x(3), y(5)
    integer(c_int) :: ey(5)
    integer :: i

    x = (/7, 8, 9/)
    y = (/1, 2, 3, 4, 5/)
    call hipCheck(hipMemcpy(d_x, c_loc(x(1)), int(nnz, c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(d_y, c_loc(y(1)), int(n, c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_isctr(handle, nnz, d_x, d_ind, d_y, rocsparse_index_base_zero))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(y(1)), d_y, int(n, c_size_t) * 4, hipMemcpyDeviceToHost))
    ey = (/7, 2, 8, 4, 9/)
    do i = 1, n
      if (y(i) /= ey(i)) call fail("rocsparse_isctr", i)
    end do
  end subroutine test_isctr

end program rocsparse_level1_variants
