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
! rocSPARSE bsrpad_value in the four precisions (Fortran 2003)
!
! The 3x3 matrix diag(1, 2, 3) stored in BSR with 2x2 blocks spans 4x4: the
! last block [3 0; 0 0] is a diagonal block that overlaps the padding. After
! rocsparse_Xbsrpad_value with the value 9 the last block must be [3 0; 0 9]
! and the first block [1 0; 0 2] must be unchanged. Done for s, d, c and z; a
! complex entry v is stored as (v, -v) and the complex pad value is (9, -9).
!!!!!!!!!!!!!!

program rocsparse_bsrpad_value_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  character(1), parameter :: prec(4) = (/"s", "d", "c", "z"/)
  integer(c_int), parameter :: m = 3, mb = 2, nnzb = 2, bd = 2
  integer(c_int), parameter :: bsr_row(3) = (/0, 1, 2/)
  integer(c_int), parameter :: bsr_col(2) = (/0, 1/)
  real(c_double), parameter :: bsr_val(8) = (/1.0d0, 0.0d0, 0.0d0, 2.0d0, 3.0d0, 0.0d0, 0.0d0, 0.0d0/)
  real(c_double), parameter :: exp_val(8) = (/1.0d0, 0.0d0, 0.0d0, 2.0d0, 3.0d0, 0.0d0, 0.0d0, 9.0d0/)

  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr
  type(c_ptr) :: d_row = c_null_ptr, d_col = c_null_ptr, d_val = c_null_ptr
  integer :: p

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_bsrpad_value_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(descr))
  call upload_ints(d_row, bsr_row)
  call upload_ints(d_col, bsr_col)

  do p = 1, 4
    call upload(d_val, bsr_val, p)
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_sbsrpad_value(handle, m, mb, nnzb, bd, 9.0_c_float, descr, d_val, d_row, d_col))
    case (2)
      call rocsparseCheck(rocsparse_dbsrpad_value(handle, m, mb, nnzb, bd, 9.0_c_double, descr, d_val, d_row, d_col))
    case (3)
      call rocsparseCheck(rocsparse_cbsrpad_value(handle, m, mb, nnzb, bd, cmplx(9.0, -9.0, c_float_complex), &
           descr, d_val, d_row, d_col))
    case (4)
      call rocsparseCheck(rocsparse_zbsrpad_value(handle, m, mb, nnzb, bd, cmplx(9.0d0, -9.0d0, c_double_complex), &
           descr, d_val, d_row, d_col))
    end select
    call hipCheck(hipDeviceSynchronize())
    call check_vals("bsrpad_value bsr_val", p, d_val, exp_val)
    call hipCheck(hipFree(d_val))
  end do

  call hipCheck(hipFree(d_col))
  call hipCheck(hipFree(d_row))
  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  write(*,*) "PASSED!"

contains

  ! Element size in bytes of precision p (1 s, 2 d, 3 c, 4 z).
  integer(c_size_t) function esz(p)
    integer, intent(in) :: p
    integer(c_size_t), parameter :: sizes(4) = (/4_c_size_t, 8_c_size_t, 8_c_size_t, 16_c_size_t/)
    esz = sizes(p)
  end function esz

  ! Allocates n values of precision p on the device.
  subroutine alloc_vals(d, n, p)
    type(c_ptr), intent(out) :: d
    integer, intent(in) :: n, p
    call hipCheck(hipMalloc(d, int(n, c_size_t) * esz(p)))
  end subroutine alloc_vals

  ! Uploads v in precision p. A complex entry holds (v, -v).
  subroutine upload(d, v, p)
    type(c_ptr), intent(out) :: d
    real(c_double), intent(in) :: v(:)
    integer, intent(in) :: p
    real(c_float), allocatable, target :: hs(:)
    real(c_double), allocatable, target :: hd(:)
    complex(c_float_complex), allocatable, target :: hc(:)
    complex(c_double_complex), allocatable, target :: hz(:)
    integer(c_size_t) :: nbytes

    nbytes = int(size(v), c_size_t) * esz(p)
    call hipCheck(hipMalloc(d, nbytes))
    select case (p)
    case (1)
      allocate(hs(size(v)))
      hs = real(v, c_float)
      call hipCheck(hipMemcpy(d, c_loc(hs(1)), nbytes, hipMemcpyHostToDevice))
    case (2)
      allocate(hd(size(v)))
      hd = v
      call hipCheck(hipMemcpy(d, c_loc(hd(1)), nbytes, hipMemcpyHostToDevice))
    case (3)
      allocate(hc(size(v)))
      hc = cmplx(v, -v, c_float_complex)
      call hipCheck(hipMemcpy(d, c_loc(hc(1)), nbytes, hipMemcpyHostToDevice))
    case (4)
      allocate(hz(size(v)))
      hz = cmplx(v, -v, c_double_complex)
      call hipCheck(hipMemcpy(d, c_loc(hz(1)), nbytes, hipMemcpyHostToDevice))
    end select
  end subroutine upload

  ! Downloads n values of precision p and compares them with expected (for
  ! complex: real part expected(i), imaginary part -expected(i)).
  subroutine check_vals(what, p, d, expected)
    character(*), intent(in) :: what
    integer, intent(in) :: p
    type(c_ptr), intent(in) :: d
    real(c_double), intent(in) :: expected(:)
    real(c_float), allocatable, target :: hs(:)
    real(c_double), allocatable, target :: hd(:)
    complex(c_float_complex), allocatable, target :: hc(:)
    complex(c_double_complex), allocatable, target :: hz(:)
    real(c_double) :: re(size(expected)), im(size(expected))
    integer(c_size_t) :: nbytes
    integer :: i, n

    n = size(expected)
    nbytes = int(n, c_size_t) * esz(p)
    im = -expected
    select case (p)
    case (1)
      allocate(hs(n))
      call hipCheck(hipMemcpy(c_loc(hs(1)), d, nbytes, hipMemcpyDeviceToHost))
      re = real(hs, c_double)
    case (2)
      allocate(hd(n))
      call hipCheck(hipMemcpy(c_loc(hd(1)), d, nbytes, hipMemcpyDeviceToHost))
      re = hd
    case (3)
      allocate(hc(n))
      call hipCheck(hipMemcpy(c_loc(hc(1)), d, nbytes, hipMemcpyDeviceToHost))
      re = real(hc, c_double)
      im = aimag(hc)
    case (4)
      allocate(hz(n))
      call hipCheck(hipMemcpy(c_loc(hz(1)), d, nbytes, hipMemcpyDeviceToHost))
      re = real(hz, c_double)
      im = aimag(hz)
    end select
    do i = 1, n
      if (abs(re(i) - expected(i)) > 1.0d-5 .or. abs(im(i) + expected(i)) > 1.0d-5) then
        write(*,*) "FAILED! ", prec(p), what, " value ", i, " = ", re(i), im(i), " expected ", expected(i)
        call exit(1)
      end if
    end do
  end subroutine check_vals

  ! Uploads an integer array.
  subroutine upload_ints(d, v)
    type(c_ptr), intent(out) :: d
    integer(c_int), intent(in) :: v(:)
    integer(c_int), allocatable, target :: h(:)

    allocate(h(size(v)))
    h = v
    call hipCheck(hipMalloc(d, int(size(v), c_size_t) * 4))
    call hipCheck(hipMemcpy(d, c_loc(h(1)), int(size(v), c_size_t) * 4, hipMemcpyHostToDevice))
  end subroutine upload_ints

end program rocsparse_bsrpad_value_variants
