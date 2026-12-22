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
! rocSPARSE general BSR conversions in the four precisions (Fortran 2003)
!
! Uses the 4x4 matrix
!
!   A = [ 1 2 0 0 ]
!       [ 0 3 0 0 ]
!       [ 0 0 4 5 ]
!       [ 6 0 0 7 ]
!
! and, for s, d, c and z (a complex entry v is stored as (v, -v)):
! - CSR -> GEBSR with 2x1 blocks (rocsparse_Xcsr2gebsr_buffer_size,
!   rocsparse_csr2gebsr_nnz, rocsparse_Xcsr2gebsr): 5 blocks
!   [1;0] [2;3] in block row 0 and [0;6] [4;0] [5;7] in block row 1;
! - GEBSR -> CSR (rocsparse_Xgebsr2csr): the 10 entries of the stored blocks;
! - GEBSR 2x1 -> GEBSR 2x2 (rocsparse_Xgebsr2gebsr_buffer_size,
!   rocsparse_gebsr2gebsr_nnz, rocsparse_Xgebsr2gebsr): the 3 blocks
!   [1 2;0 3], [0 0;6 0] and [4 5;0 7] stored row by row;
! - GEBSR -> GEBSC (rocsparse_Xgebsr2gebsc_buffer_size, rocsparse_Xgebsr2gebsc):
!   block column pointers 0,2,3,4,5, block row indices 0,1,0,1,1, blocks copied
!   unchanged.
! Every index array and value array is checked on the host.
!!!!!!!!!!!!!!

program rocsparse_gebsr_conversion_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  character(1), parameter :: prec(4) = (/"s", "d", "c", "z"/)
  integer(c_int), parameter :: m = 4, n = 4, rbd = 2, cbd = 1, mb = 2, nb = 4, nnzb = 5
  integer(c_int), parameter :: rbd_c = 2, cbd_c = 2, nnzb_c = 3
  integer(c_int), parameter :: csr_row(5) = (/0, 2, 3, 5, 7/)
  integer(c_int), parameter :: csr_col(7) = (/0, 1, 1, 2, 3, 0, 3/)
  real(c_double), parameter :: csr_val(7) = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0, 6.0d0, 7.0d0/)
  integer(c_int), parameter :: gb_row(3) = (/0, 2, 5/)
  integer(c_int), parameter :: gb_col(5) = (/0, 1, 0, 2, 3/)
  real(c_double), parameter :: gb_val(10) = (/1.0d0, 0.0d0, 2.0d0, 3.0d0, 0.0d0, 6.0d0, 4.0d0, 0.0d0, 5.0d0, 7.0d0/)
  integer(c_int), parameter :: out_row(5) = (/0, 2, 4, 7, 10/)
  integer(c_int), parameter :: out_col(10) = (/0, 1, 0, 1, 0, 2, 3, 0, 2, 3/)
  real(c_double), parameter :: out_val(10) = (/1.0d0, 2.0d0, 0.0d0, 3.0d0, 0.0d0, 4.0d0, 5.0d0, 6.0d0, 0.0d0, 7.0d0/)
  integer(c_int), parameter :: c_row(3) = (/0, 1, 3/)
  integer(c_int), parameter :: c_col(3) = (/0, 0, 1/)
  real(c_double), parameter :: c_val(12) = (/1.0d0, 2.0d0, 0.0d0, 3.0d0, 0.0d0, 0.0d0, 6.0d0, 0.0d0, &
                                             4.0d0, 5.0d0, 0.0d0, 7.0d0/)
  integer(c_int), parameter :: bsc_ptr(5) = (/0, 2, 3, 4, 5/)
  integer(c_int), parameter :: bsc_ind(5) = (/0, 1, 0, 1, 1/)
  real(c_double), parameter :: bsc_val(10) = (/1.0d0, 0.0d0, 0.0d0, 6.0d0, 2.0d0, 3.0d0, 4.0d0, 0.0d0, 5.0d0, 7.0d0/)

  type(c_ptr) :: handle = c_null_ptr, csr_descr = c_null_ptr, gb_descr = c_null_ptr, c_descr = c_null_ptr
  type(c_ptr) :: d_csr_row = c_null_ptr, d_csr_col = c_null_ptr, d_csr_val = c_null_ptr
  type(c_ptr) :: d_gb_row = c_null_ptr, d_gb_col = c_null_ptr, d_gb_val = c_null_ptr
  type(c_ptr) :: d_out_row = c_null_ptr, d_out_col = c_null_ptr, d_out_val = c_null_ptr
  type(c_ptr) :: d_c_row = c_null_ptr, d_c_col = c_null_ptr, d_c_val = c_null_ptr
  type(c_ptr) :: d_bsc_ptr = c_null_ptr, d_bsc_ind = c_null_ptr, d_bsc_val = c_null_ptr
  type(c_ptr) :: d_buf = c_null_ptr
  integer(c_size_t), target :: buf_size
  integer(c_int), target :: nnz_out
  integer :: p

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_gebsr_conversion_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(csr_descr))
  call rocsparseCheck(rocsparse_create_mat_descr(gb_descr))
  call rocsparseCheck(rocsparse_create_mat_descr(c_descr))

  call upload_ints(d_csr_row, csr_row)
  call upload_ints(d_csr_col, csr_col)
  call hipCheck(hipMalloc(d_gb_row, int(mb + 1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_gb_col, int(nnzb, c_size_t) * 4))
  call hipCheck(hipMalloc(d_out_row, int(m + 1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_out_col, int(10, c_size_t) * 4))
  call hipCheck(hipMalloc(d_c_row, int(mb + 1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_c_col, int(nnzb_c, c_size_t) * 4))
  call hipCheck(hipMalloc(d_bsc_ptr, int(nb + 1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_bsc_ind, int(nnzb, c_size_t) * 4))

  do p = 1, 4
    call upload(d_csr_val, csr_val, p)
    call alloc_vals(d_gb_val, nnzb * rbd * cbd, p)
    call alloc_vals(d_out_val, 10, p)
    call alloc_vals(d_c_val, nnzb_c * rbd_c * cbd_c, p)
    call alloc_vals(d_bsc_val, nnzb * rbd * cbd, p)

    ! CSR -> GEBSR with 2x1 blocks.
    buf_size = 0
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_scsr2gebsr_buffer_size(handle, rocsparse_direction_row, m, n, csr_descr, &
           d_csr_val, d_csr_row, d_csr_col, rbd, cbd, c_loc(buf_size)))
    case (2)
      call rocsparseCheck(rocsparse_dcsr2gebsr_buffer_size(handle, rocsparse_direction_row, m, n, csr_descr, &
           d_csr_val, d_csr_row, d_csr_col, rbd, cbd, c_loc(buf_size)))
    case (3)
      call rocsparseCheck(rocsparse_ccsr2gebsr_buffer_size(handle, rocsparse_direction_row, m, n, csr_descr, &
           d_csr_val, d_csr_row, d_csr_col, rbd, cbd, c_loc(buf_size)))
    case (4)
      call rocsparseCheck(rocsparse_zcsr2gebsr_buffer_size(handle, rocsparse_direction_row, m, n, csr_descr, &
           d_csr_val, d_csr_row, d_csr_col, rbd, cbd, c_loc(buf_size)))
    end select
    call hipCheck(hipMalloc(d_buf, max(buf_size, 4_c_size_t)))
    nnz_out = -1
    call rocsparseCheck(rocsparse_csr2gebsr_nnz(handle, rocsparse_direction_row, m, n, csr_descr, d_csr_row, &
         d_csr_col, gb_descr, d_gb_row, rbd, cbd, c_loc(nnz_out), d_buf))
    call hipCheck(hipDeviceSynchronize())
    if (nnz_out /= nnzb) then
      write(*,*) "FAILED! ", prec(p), " rocsparse_csr2gebsr_nnz: nnzb = ", nnz_out, " expected ", nnzb
      call exit(1)
    end if
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_scsr2gebsr(handle, rocsparse_direction_row, m, n, csr_descr, d_csr_val, &
           d_csr_row, d_csr_col, gb_descr, d_gb_val, d_gb_row, d_gb_col, rbd, cbd, d_buf))
    case (2)
      call rocsparseCheck(rocsparse_dcsr2gebsr(handle, rocsparse_direction_row, m, n, csr_descr, d_csr_val, &
           d_csr_row, d_csr_col, gb_descr, d_gb_val, d_gb_row, d_gb_col, rbd, cbd, d_buf))
    case (3)
      call rocsparseCheck(rocsparse_ccsr2gebsr(handle, rocsparse_direction_row, m, n, csr_descr, d_csr_val, &
           d_csr_row, d_csr_col, gb_descr, d_gb_val, d_gb_row, d_gb_col, rbd, cbd, d_buf))
    case (4)
      call rocsparseCheck(rocsparse_zcsr2gebsr(handle, rocsparse_direction_row, m, n, csr_descr, d_csr_val, &
           d_csr_row, d_csr_col, gb_descr, d_gb_val, d_gb_row, d_gb_col, rbd, cbd, d_buf))
    end select
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipFree(d_buf))
    call check_ints("csr2gebsr bsr_row_ptr", p, d_gb_row, gb_row)
    call check_ints("csr2gebsr bsr_col_ind", p, d_gb_col, gb_col)
    call check_vals("csr2gebsr bsr_val", p, d_gb_val, gb_val)

    ! GEBSR -> CSR.
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_sgebsr2csr(handle, rocsparse_direction_row, mb, nb, gb_descr, d_gb_val, &
           d_gb_row, d_gb_col, rbd, cbd, csr_descr, d_out_val, d_out_row, d_out_col))
    case (2)
      call rocsparseCheck(rocsparse_dgebsr2csr(handle, rocsparse_direction_row, mb, nb, gb_descr, d_gb_val, &
           d_gb_row, d_gb_col, rbd, cbd, csr_descr, d_out_val, d_out_row, d_out_col))
    case (3)
      call rocsparseCheck(rocsparse_cgebsr2csr(handle, rocsparse_direction_row, mb, nb, gb_descr, d_gb_val, &
           d_gb_row, d_gb_col, rbd, cbd, csr_descr, d_out_val, d_out_row, d_out_col))
    case (4)
      call rocsparseCheck(rocsparse_zgebsr2csr(handle, rocsparse_direction_row, mb, nb, gb_descr, d_gb_val, &
           d_gb_row, d_gb_col, rbd, cbd, csr_descr, d_out_val, d_out_row, d_out_col))
    end select
    call hipCheck(hipDeviceSynchronize())
    call check_ints("gebsr2csr csr_row_ptr", p, d_out_row, out_row)
    call check_ints("gebsr2csr csr_col_ind", p, d_out_col, out_col)
    call check_vals("gebsr2csr csr_val", p, d_out_val, out_val)

    ! GEBSR 2x1 -> GEBSR 2x2.
    buf_size = 0
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_sgebsr2gebsr_buffer_size(handle, rocsparse_direction_row, mb, nb, nnzb, &
           gb_descr, d_gb_val, d_gb_row, d_gb_col, rbd, cbd, rbd_c, cbd_c, c_loc(buf_size)))
    case (2)
      call rocsparseCheck(rocsparse_dgebsr2gebsr_buffer_size(handle, rocsparse_direction_row, mb, nb, nnzb, &
           gb_descr, d_gb_val, d_gb_row, d_gb_col, rbd, cbd, rbd_c, cbd_c, c_loc(buf_size)))
    case (3)
      call rocsparseCheck(rocsparse_cgebsr2gebsr_buffer_size(handle, rocsparse_direction_row, mb, nb, nnzb, &
           gb_descr, d_gb_val, d_gb_row, d_gb_col, rbd, cbd, rbd_c, cbd_c, c_loc(buf_size)))
    case (4)
      call rocsparseCheck(rocsparse_zgebsr2gebsr_buffer_size(handle, rocsparse_direction_row, mb, nb, nnzb, &
           gb_descr, d_gb_val, d_gb_row, d_gb_col, rbd, cbd, rbd_c, cbd_c, c_loc(buf_size)))
    end select
    call hipCheck(hipMalloc(d_buf, max(buf_size, 4_c_size_t)))
    nnz_out = -1
    call rocsparseCheck(rocsparse_gebsr2gebsr_nnz(handle, rocsparse_direction_row, mb, nb, nnzb, gb_descr, &
         d_gb_row, d_gb_col, rbd, cbd, c_descr, d_c_row, rbd_c, cbd_c, c_loc(nnz_out), d_buf))
    call hipCheck(hipDeviceSynchronize())
    if (nnz_out /= nnzb_c) then
      write(*,*) "FAILED! ", prec(p), " rocsparse_gebsr2gebsr_nnz: nnzb = ", nnz_out, " expected ", nnzb_c
      call exit(1)
    end if
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_sgebsr2gebsr(handle, rocsparse_direction_row, mb, nb, nnzb, gb_descr, &
           d_gb_val, d_gb_row, d_gb_col, rbd, cbd, c_descr, d_c_val, d_c_row, d_c_col, rbd_c, cbd_c, d_buf))
    case (2)
      call rocsparseCheck(rocsparse_dgebsr2gebsr(handle, rocsparse_direction_row, mb, nb, nnzb, gb_descr, &
           d_gb_val, d_gb_row, d_gb_col, rbd, cbd, c_descr, d_c_val, d_c_row, d_c_col, rbd_c, cbd_c, d_buf))
    case (3)
      call rocsparseCheck(rocsparse_cgebsr2gebsr(handle, rocsparse_direction_row, mb, nb, nnzb, gb_descr, &
           d_gb_val, d_gb_row, d_gb_col, rbd, cbd, c_descr, d_c_val, d_c_row, d_c_col, rbd_c, cbd_c, d_buf))
    case (4)
      call rocsparseCheck(rocsparse_zgebsr2gebsr(handle, rocsparse_direction_row, mb, nb, nnzb, gb_descr, &
           d_gb_val, d_gb_row, d_gb_col, rbd, cbd, c_descr, d_c_val, d_c_row, d_c_col, rbd_c, cbd_c, d_buf))
    end select
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipFree(d_buf))
    call check_ints("gebsr2gebsr bsr_row_ptr", p, d_c_row, c_row)
    call check_ints("gebsr2gebsr bsr_col_ind", p, d_c_col, c_col)
    call check_vals("gebsr2gebsr bsr_val", p, d_c_val, c_val)

    ! GEBSR -> GEBSC.
    buf_size = 0
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_sgebsr2gebsc_buffer_size(handle, mb, nb, nnzb, d_gb_val, d_gb_row, d_gb_col, &
           rbd, cbd, c_loc(buf_size)))
    case (2)
      call rocsparseCheck(rocsparse_dgebsr2gebsc_buffer_size(handle, mb, nb, nnzb, d_gb_val, d_gb_row, d_gb_col, &
           rbd, cbd, c_loc(buf_size)))
    case (3)
      call rocsparseCheck(rocsparse_cgebsr2gebsc_buffer_size(handle, mb, nb, nnzb, d_gb_val, d_gb_row, d_gb_col, &
           rbd, cbd, c_loc(buf_size)))
    case (4)
      call rocsparseCheck(rocsparse_zgebsr2gebsc_buffer_size(handle, mb, nb, nnzb, d_gb_val, d_gb_row, d_gb_col, &
           rbd, cbd, c_loc(buf_size)))
    end select
    call hipCheck(hipMalloc(d_buf, max(buf_size, 4_c_size_t)))
    select case (p)
    case (1)
      call rocsparseCheck(rocsparse_sgebsr2gebsc(handle, mb, nb, nnzb, d_gb_val, d_gb_row, d_gb_col, rbd, cbd, &
           d_bsc_val, d_bsc_ind, d_bsc_ptr, rocsparse_action_numeric, rocsparse_index_base_zero, d_buf))
    case (2)
      call rocsparseCheck(rocsparse_dgebsr2gebsc(handle, mb, nb, nnzb, d_gb_val, d_gb_row, d_gb_col, rbd, cbd, &
           d_bsc_val, d_bsc_ind, d_bsc_ptr, rocsparse_action_numeric, rocsparse_index_base_zero, d_buf))
    case (3)
      call rocsparseCheck(rocsparse_cgebsr2gebsc(handle, mb, nb, nnzb, d_gb_val, d_gb_row, d_gb_col, rbd, cbd, &
           d_bsc_val, d_bsc_ind, d_bsc_ptr, rocsparse_action_numeric, rocsparse_index_base_zero, d_buf))
    case (4)
      call rocsparseCheck(rocsparse_zgebsr2gebsc(handle, mb, nb, nnzb, d_gb_val, d_gb_row, d_gb_col, rbd, cbd, &
           d_bsc_val, d_bsc_ind, d_bsc_ptr, rocsparse_action_numeric, rocsparse_index_base_zero, d_buf))
    end select
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipFree(d_buf))
    call check_ints("gebsr2gebsc bsc_col_ptr", p, d_bsc_ptr, bsc_ptr)
    call check_ints("gebsr2gebsc bsc_row_ind", p, d_bsc_ind, bsc_ind)
    call check_vals("gebsr2gebsc bsc_val", p, d_bsc_val, bsc_val)

    call hipCheck(hipFree(d_bsc_val))
    call hipCheck(hipFree(d_c_val))
    call hipCheck(hipFree(d_out_val))
    call hipCheck(hipFree(d_gb_val))
    call hipCheck(hipFree(d_csr_val))
  end do

  call hipCheck(hipFree(d_bsc_ind))
  call hipCheck(hipFree(d_bsc_ptr))
  call hipCheck(hipFree(d_c_col))
  call hipCheck(hipFree(d_c_row))
  call hipCheck(hipFree(d_out_col))
  call hipCheck(hipFree(d_out_row))
  call hipCheck(hipFree(d_gb_col))
  call hipCheck(hipFree(d_gb_row))
  call hipCheck(hipFree(d_csr_col))
  call hipCheck(hipFree(d_csr_row))
  call rocsparseCheck(rocsparse_destroy_mat_descr(c_descr))
  call rocsparseCheck(rocsparse_destroy_mat_descr(gb_descr))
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

end program rocsparse_gebsr_conversion_variants
