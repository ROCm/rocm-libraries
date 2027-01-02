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
! rocSPARSE CSR <-> BSR conversions in the four precisions (Fortran 2003)
!
! Converts the 4x4 CSR matrix
!
!   A = [ 1 2 0 0 ]
!       [ 0 3 0 0 ]
!       [ 0 0 4 5 ]
!       [ 6 0 0 7 ]
!
! to BSR with 2x2 blocks stored row by row (rocsparse_csr2bsr_nnz, then
! rocsparse_Xcsr2bsr), checks the block row pointers, block column indices and
! block values, then converts that BSR matrix back to CSR (rocsparse_Xbsr2csr).
! The CSR result keeps every entry of the stored blocks, zeros included, so it
! has 12 entries. Done for s, d, c and z; a complex entry v is stored as (v, -v).
!!!!!!!!!!!!!!

program rocsparse_bsr_conversion_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  character(1), parameter :: prec(4) = (/"s", "d", "c", "z"/)
  integer(c_int), parameter :: m = 4, n = 4, nnz = 7, bd = 2, mb = 2, nb = 2
  integer(c_int), parameter :: csr_row(5) = (/0, 2, 3, 5, 7/)
  integer(c_int), parameter :: csr_col(7) = (/0, 1, 1, 2, 3, 0, 3/)
  real(c_double), parameter :: csr_val(7) = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0, 6.0d0, 7.0d0/)
  integer(c_int), parameter :: bsr_row(3) = (/0, 1, 3/)
  integer(c_int), parameter :: bsr_col(3) = (/0, 0, 1/)
  real(c_double), parameter :: bsr_val(12) = (/1.0d0, 2.0d0, 0.0d0, 3.0d0, 0.0d0, 0.0d0, 6.0d0, 0.0d0, &
                                               4.0d0, 5.0d0, 0.0d0, 7.0d0/)
  integer(c_int), parameter :: out_row(5) = (/0, 2, 4, 8, 12/)
  integer(c_int), parameter :: out_col(12) = (/0, 1, 0, 1, 0, 1, 2, 3, 0, 1, 2, 3/)
  real(c_double), parameter :: out_val(12) = (/1.0d0, 2.0d0, 0.0d0, 3.0d0, 0.0d0, 0.0d0, 4.0d0, 5.0d0, &
                                               6.0d0, 0.0d0, 0.0d0, 7.0d0/)

  type(c_ptr) :: handle = c_null_ptr, csr_descr = c_null_ptr, bsr_descr = c_null_ptr
  type(c_ptr) :: d_csr_row = c_null_ptr, d_csr_col = c_null_ptr, d_csr_val = c_null_ptr
  type(c_ptr) :: d_bsr_row = c_null_ptr, d_bsr_col = c_null_ptr, d_bsr_val = c_null_ptr
  type(c_ptr) :: d_out_row = c_null_ptr, d_out_col = c_null_ptr, d_out_val = c_null_ptr
  integer(c_int), target :: nnzb
  integer :: p

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_bsr_conversion_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(csr_descr))
  call rocsparseCheck(rocsparse_create_mat_descr(bsr_descr))

  call upload_ints(d_csr_row, csr_row)
  call upload_ints(d_csr_col, csr_col)
  call hipCheck(hipMalloc(d_bsr_row, int(mb + 1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_bsr_col, int(3, c_size_t) * 4))
  call hipCheck(hipMalloc(d_out_row, int(m + 1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_out_col, int(12, c_size_t) * 4))

  do p = 1, 4
    call upload(d_csr_val, csr_val, p)
    call alloc_vals(d_bsr_val, 3 * bd * bd, p)
    call alloc_vals(d_out_val, 12, p)

    ! CSR -> BSR: block row pointers and number of blocks first.
    nnzb = -1
    call rocsparseCheck(rocsparse_csr2bsr_nnz(handle, rocsparse_direction_row, m, n, csr_descr, d_csr_row, &
         d_csr_col, bd, bsr_descr, d_bsr_row, c_loc(nnzb)))
    call hipCheck(hipDeviceSynchronize())
    if (nnzb /= 3) then
      write(*,*) "FAILED! rocsparse_csr2bsr_nnz: nnzb = ", nnzb, " expected 3"
      call exit(1)
    end if
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_scsr2bsr(handle, rocsparse_direction_row, m, n, csr_descr, d_csr_val, &
           d_csr_row, d_csr_col, bd, bsr_descr, d_bsr_val, d_bsr_row, d_bsr_col))
    case (2)
      call rocsparseCheck(rocsparse_dcsr2bsr(handle, rocsparse_direction_row, m, n, csr_descr, d_csr_val, &
           d_csr_row, d_csr_col, bd, bsr_descr, d_bsr_val, d_bsr_row, d_bsr_col))
    case (3)
      call rocsparseCheck(rocsparse_ccsr2bsr(handle, rocsparse_direction_row, m, n, csr_descr, d_csr_val, &
           d_csr_row, d_csr_col, bd, bsr_descr, d_bsr_val, d_bsr_row, d_bsr_col))
    case (4)
      call rocsparseCheck(rocsparse_zcsr2bsr(handle, rocsparse_direction_row, m, n, csr_descr, d_csr_val, &
           d_csr_row, d_csr_col, bd, bsr_descr, d_bsr_val, d_bsr_row, d_bsr_col))
    end select
    call hipCheck(hipDeviceSynchronize())
    call check_ints("csr2bsr bsr_row_ptr", p, d_bsr_row, bsr_row)
    call check_ints("csr2bsr bsr_col_ind", p, d_bsr_col, bsr_col)
    call check_vals("csr2bsr bsr_val", p, d_bsr_val, bsr_val)

    ! BSR -> CSR from the blocks computed above.
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_sbsr2csr(handle, rocsparse_direction_row, mb, nb, bsr_descr, d_bsr_val, &
           d_bsr_row, d_bsr_col, bd, csr_descr, d_out_val, d_out_row, d_out_col))
    case (2)
      call rocsparseCheck(rocsparse_dbsr2csr(handle, rocsparse_direction_row, mb, nb, bsr_descr, d_bsr_val, &
           d_bsr_row, d_bsr_col, bd, csr_descr, d_out_val, d_out_row, d_out_col))
    case (3)
      call rocsparseCheck(rocsparse_cbsr2csr(handle, rocsparse_direction_row, mb, nb, bsr_descr, d_bsr_val, &
           d_bsr_row, d_bsr_col, bd, csr_descr, d_out_val, d_out_row, d_out_col))
    case (4)
      call rocsparseCheck(rocsparse_zbsr2csr(handle, rocsparse_direction_row, mb, nb, bsr_descr, d_bsr_val, &
           d_bsr_row, d_bsr_col, bd, csr_descr, d_out_val, d_out_row, d_out_col))
    end select
    call hipCheck(hipDeviceSynchronize())
    call check_ints("bsr2csr csr_row_ptr", p, d_out_row, out_row)
    call check_ints("bsr2csr csr_col_ind", p, d_out_col, out_col)
    call check_vals("bsr2csr csr_val", p, d_out_val, out_val)

    call hipCheck(hipFree(d_out_val))
    call hipCheck(hipFree(d_bsr_val))
    call hipCheck(hipFree(d_csr_val))
  end do

  call hipCheck(hipFree(d_out_col))
  call hipCheck(hipFree(d_out_row))
  call hipCheck(hipFree(d_bsr_col))
  call hipCheck(hipFree(d_bsr_row))
  call hipCheck(hipFree(d_csr_col))
  call hipCheck(hipFree(d_csr_row))
  call rocsparseCheck(rocsparse_destroy_mat_descr(bsr_descr))
  call rocsparseCheck(rocsparse_destroy_mat_descr(csr_descr))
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

  ! Downloads an integer device array and compares it with expected.
  subroutine check_ints(what, p, d, expected)
    character(*), intent(in) :: what
    integer, intent(in) :: p
    type(c_ptr), intent(in) :: d
    integer(c_int), intent(in) :: expected(:)
    integer(c_int), allocatable, target :: h(:)
    integer :: i

    allocate(h(size(expected)))
    call hipCheck(hipMemcpy(c_loc(h(1)), d, int(size(expected), c_size_t) * 4, hipMemcpyDeviceToHost))
    do i = 1, size(expected)
      if (h(i) /= expected(i)) then
        write(*,*) "FAILED! ", prec(p), what, " index ", i, " = ", h(i), " expected ", expected(i)
        call exit(1)
      end if
    end do
  end subroutine check_ints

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

end program rocsparse_bsr_conversion_variants
