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
! rocSPARSE CSR <-> ELL and CSR <-> HYB conversions in the four precisions
! (Fortran 2003)
!
! Uses the 4x4 CSR matrix
!
!   A = [ 1 2 0 0 ]
!       [ 0 3 0 0 ]
!       [ 0 0 4 5 ]
!       [ 6 0 0 7 ]
!
! and, for s, d, c and z (a complex entry v is stored as (v, -v)):
! - rocsparse_csr2ell_width returns 2, rocsparse_Xcsr2ell stores the entries
!   column by column (entry k of row i at position k*m+i); the padding slot of
!   row 1 is not checked;
! - rocsparse_ell2csr_nnz and rocsparse_Xell2csr bring that ELL matrix back to
!   the original CSR arrays;
! - rocsparse_Xcsr2hyb with a user ELL width of 1 (so the second entry of rows
!   0, 2 and 3 goes to the COO part), rocsparse_copy_hyb_mat into a second HYB
!   matrix, then rocsparse_hyb2csr_buffer_size and rocsparse_Xhyb2csr on both
!   HYB matrices give the original CSR arrays back.
!!!!!!!!!!!!!!

program rocsparse_ell_hyb_conversion_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  character(1), parameter :: prec(4) = (/"s", "d", "c", "z"/)
  integer(c_int), parameter :: m = 4, n = 4, nnz = 7
  integer(c_int), parameter :: csr_row(5) = (/0, 2, 3, 5, 7/)
  integer(c_int), parameter :: csr_col(7) = (/0, 1, 1, 2, 3, 0, 3/)
  real(c_double), parameter :: csr_val(7) = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0, 6.0d0, 7.0d0/)
  ! Column-major ELL of width 2, entry 6 is the padding of row 1.
  integer, parameter :: pad = 6
  integer(c_int), parameter :: ell_col(8) = (/0, 1, 2, 0, 1, -1, 3, 3/)
  real(c_double), parameter :: ell_val(8) = (/1.0d0, 3.0d0, 4.0d0, 6.0d0, 2.0d0, 0.0d0, 5.0d0, 7.0d0/)

  type(c_ptr) :: handle = c_null_ptr, csr_descr = c_null_ptr, ell_descr = c_null_ptr
  type(c_ptr) :: hyb = c_null_ptr, hyb_copy = c_null_ptr, h = c_null_ptr
  type(c_ptr) :: d_csr_row = c_null_ptr, d_csr_col = c_null_ptr, d_csr_val = c_null_ptr
  type(c_ptr) :: d_ell_col = c_null_ptr, d_ell_val = c_null_ptr
  type(c_ptr) :: d_out_row = c_null_ptr, d_out_col = c_null_ptr, d_out_val = c_null_ptr
  type(c_ptr) :: d_buf = c_null_ptr
  integer(c_int), target :: ell_width, nnz_out
  integer(c_size_t), target :: buf_size
  integer :: p, k

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_ell_hyb_conversion_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(csr_descr))
  call rocsparseCheck(rocsparse_create_mat_descr(ell_descr))

  call upload_ints(d_csr_row, csr_row)
  call upload_ints(d_csr_col, csr_col)
  call hipCheck(hipMalloc(d_ell_col, int(8, c_size_t) * 4))
  call hipCheck(hipMalloc(d_out_row, int(m + 1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_out_col, int(nnz, c_size_t) * 4))

  ! The ELL width does not depend on the precision.
  ell_width = -1
  call rocsparseCheck(rocsparse_csr2ell_width(handle, m, csr_descr, d_csr_row, ell_descr, c_loc(ell_width)))
  call hipCheck(hipDeviceSynchronize())
  if (ell_width /= 2) then
    write(*,*) "FAILED! rocsparse_csr2ell_width = ", ell_width, " expected 2"
    call exit(1)
  end if

  do p = 1, 4
    call upload(d_csr_val, csr_val, p)
    call alloc_vals(d_ell_val, 8, p)
    call alloc_vals(d_out_val, nnz, p)

    ! CSR -> ELL.
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_scsr2ell(handle, m, csr_descr, d_csr_val, d_csr_row, d_csr_col, ell_descr, &
           ell_width, d_ell_val, d_ell_col))
    case (2)
      call rocsparseCheck(rocsparse_dcsr2ell(handle, m, csr_descr, d_csr_val, d_csr_row, d_csr_col, ell_descr, &
           ell_width, d_ell_val, d_ell_col))
    case (3)
      call rocsparseCheck(rocsparse_ccsr2ell(handle, m, csr_descr, d_csr_val, d_csr_row, d_csr_col, ell_descr, &
           ell_width, d_ell_val, d_ell_col))
    case (4)
      call rocsparseCheck(rocsparse_zcsr2ell(handle, m, csr_descr, d_csr_val, d_csr_row, d_csr_col, ell_descr, &
           ell_width, d_ell_val, d_ell_col))
    end select
    call hipCheck(hipDeviceSynchronize())
    call check_ints("csr2ell ell_col_ind", p, d_ell_col, ell_col, pad)
    call check_vals("csr2ell ell_val", p, d_ell_val, ell_val, pad)

    ! ELL -> CSR.
    call hipCheck(hipMemset(d_out_row, 0, int(m + 1, c_size_t) * 4))
    nnz_out = -1
    call rocsparseCheck(rocsparse_ell2csr_nnz(handle, m, n, ell_descr, ell_width, d_ell_col, csr_descr, &
         d_out_row, c_loc(nnz_out)))
    call hipCheck(hipDeviceSynchronize())
    if (nnz_out /= nnz) then
      write(*,*) "FAILED! ", prec(p), " rocsparse_ell2csr_nnz = ", nnz_out, " expected ", nnz
      call exit(1)
    end if
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_sell2csr(handle, m, n, ell_descr, ell_width, d_ell_val, d_ell_col, csr_descr, &
           d_out_val, d_out_row, d_out_col))
    case (2)
      call rocsparseCheck(rocsparse_dell2csr(handle, m, n, ell_descr, ell_width, d_ell_val, d_ell_col, csr_descr, &
           d_out_val, d_out_row, d_out_col))
    case (3)
      call rocsparseCheck(rocsparse_cell2csr(handle, m, n, ell_descr, ell_width, d_ell_val, d_ell_col, csr_descr, &
           d_out_val, d_out_row, d_out_col))
    case (4)
      call rocsparseCheck(rocsparse_zell2csr(handle, m, n, ell_descr, ell_width, d_ell_val, d_ell_col, csr_descr, &
           d_out_val, d_out_row, d_out_col))
    end select
    call hipCheck(hipDeviceSynchronize())
    call check_ints("ell2csr csr_row_ptr", p, d_out_row, csr_row)
    call check_ints("ell2csr csr_col_ind", p, d_out_col, csr_col)
    call check_vals("ell2csr csr_val", p, d_out_val, csr_val)

    ! CSR -> HYB with an ELL part of width 1, then a copy of the HYB matrix.
    call rocsparseCheck(rocsparse_create_hyb_mat(hyb))
    call rocsparseCheck(rocsparse_create_hyb_mat(hyb_copy))
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_scsr2hyb(handle, m, n, csr_descr, d_csr_val, d_csr_row, d_csr_col, hyb, 1, &
           rocsparse_hyb_partition_user))
    case (2)
      call rocsparseCheck(rocsparse_dcsr2hyb(handle, m, n, csr_descr, d_csr_val, d_csr_row, d_csr_col, hyb, 1, &
           rocsparse_hyb_partition_user))
    case (3)
      call rocsparseCheck(rocsparse_ccsr2hyb(handle, m, n, csr_descr, d_csr_val, d_csr_row, d_csr_col, hyb, 1, &
           rocsparse_hyb_partition_user))
    case (4)
      call rocsparseCheck(rocsparse_zcsr2hyb(handle, m, n, csr_descr, d_csr_val, d_csr_row, d_csr_col, hyb, 1, &
           rocsparse_hyb_partition_user))
    end select
    call hipCheck(hipDeviceSynchronize())
    call rocsparseCheck(rocsparse_copy_hyb_mat(hyb_copy, hyb))
    call hipCheck(hipDeviceSynchronize())

    ! HYB -> CSR from the original and from the copy.
    do k = 1, 2
      if (k == 1) then
        h = hyb
      else
        h = hyb_copy
      end if
      call hipCheck(hipMemset(d_out_row, 0, int(m + 1, c_size_t) * 4))
      call hipCheck(hipMemset(d_out_col, 0, int(nnz, c_size_t) * 4))
      call hipCheck(hipMemset(d_out_val, 0, int(nnz, c_size_t) * esz(p)))
      buf_size = 0
      call rocsparseCheck(rocsparse_hyb2csr_buffer_size(handle, csr_descr, h, d_out_row, c_loc(buf_size)))
      call hipCheck(hipMalloc(d_buf, max(buf_size, 4_c_size_t)))
      select case (p)
      case (1)
        call rocsparseCheck(rocsparse_shyb2csr(handle, csr_descr, h, d_out_val, d_out_row, d_out_col, d_buf))
      case (2)
        call rocsparseCheck(rocsparse_dhyb2csr(handle, csr_descr, h, d_out_val, d_out_row, d_out_col, d_buf))
      case (3)
        call rocsparseCheck(rocsparse_chyb2csr(handle, csr_descr, h, d_out_val, d_out_row, d_out_col, d_buf))
      case (4)
        call rocsparseCheck(rocsparse_zhyb2csr(handle, csr_descr, h, d_out_val, d_out_row, d_out_col, d_buf))
      end select
      call hipCheck(hipDeviceSynchronize())
      call hipCheck(hipFree(d_buf))
      call check_ints("hyb2csr csr_row_ptr", p, d_out_row, csr_row)
      call check_ints("hyb2csr csr_col_ind", p, d_out_col, csr_col)
      call check_vals("hyb2csr csr_val", p, d_out_val, csr_val)
    end do

    call rocsparseCheck(rocsparse_destroy_hyb_mat(hyb_copy))
    call rocsparseCheck(rocsparse_destroy_hyb_mat(hyb))
    call hipCheck(hipFree(d_out_val))
    call hipCheck(hipFree(d_ell_val))
    call hipCheck(hipFree(d_csr_val))
  end do

  call hipCheck(hipFree(d_out_col))
  call hipCheck(hipFree(d_out_row))
  call hipCheck(hipFree(d_ell_col))
  call hipCheck(hipFree(d_csr_col))
  call hipCheck(hipFree(d_csr_row))
  call rocsparseCheck(rocsparse_destroy_mat_descr(ell_descr))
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
  ! complex: real part expected(i), imaginary part -expected(i)). Entry skip,
  ! if given, is not checked.
  subroutine check_vals(what, p, d, expected, skip)
    character(*), intent(in) :: what
    integer, intent(in) :: p
    type(c_ptr), intent(in) :: d
    real(c_double), intent(in) :: expected(:)
    integer, intent(in), optional :: skip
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
      if (present(skip)) then
        if (i == skip) cycle
      end if
      if (abs(re(i) - expected(i)) > 1.0d-5 .or. abs(im(i) + expected(i)) > 1.0d-5) then
        write(*,*) "FAILED! ", prec(p), what, " value ", i, " = ", re(i), im(i), " expected ", expected(i)
        call exit(1)
      end if
    end do
  end subroutine check_vals

  ! Downloads an integer device array and compares it with expected, except
  ! entry skip if given.
  subroutine check_ints(what, p, d, expected, skip)
    character(*), intent(in) :: what
    integer, intent(in) :: p
    type(c_ptr), intent(in) :: d
    integer(c_int), intent(in) :: expected(:)
    integer, intent(in), optional :: skip
    integer(c_int), allocatable, target :: h(:)
    integer :: i

    allocate(h(size(expected)))
    call hipCheck(hipMemcpy(c_loc(h(1)), d, int(size(expected), c_size_t) * 4, hipMemcpyDeviceToHost))
    do i = 1, size(expected)
      if (present(skip)) then
        if (i == skip) cycle
      end if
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

end program rocsparse_ell_hyb_conversion_variants
