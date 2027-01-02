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
! rocSPARSE sparse and dense descriptor creation (Fortran 2003)
!
! Creates one descriptor of every storage format that has no test yet over a
! 4x4 diagonal matrix (2x2 blocks for BSR and blocked ELL), checks each create
! succeeds and returns a non-null descriptor, reads the format of the sparse
! matrices back with rocsparse_spmat_get_format, and destroys everything in
! the reverse order. The const variants take the same arguments as the plain
! ones. Also covers the HYB matrix, the const dense vector and matrix, and the
! size-one dense vector built by rocsparse_dnvec_descr_create_scalar.
!!!!!!!!!!!!!!

program rocsparse_spmat_create_destroy

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int64_t), parameter :: n = 4, nnz = 4

  ! d_int holds 0..15, so its first entries serve as the CSR/CSC pointer
  ! array (0,1,2,3,4) and as the row and column indices (0,1,2,3).
  integer(c_int), target :: h_int(16)
  integer(c_int), target :: h_aos(8) = (/0, 0, 1, 1, 2, 2, 3, 3/)
  integer(c_int), target :: h_sell(3) = (/0, 2, 4/)
  real(c_double), target :: h_val(16)
  real(c_double), target :: h_alpha = 2.0d0

  type(c_ptr) :: d_int = c_null_ptr, d_aos = c_null_ptr, d_sell = c_null_ptr, d_val = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, hyb = c_null_ptr
  type(c_ptr) :: spv = c_null_ptr, coo = c_null_ptr, aos = c_null_ptr
  type(c_ptr) :: bsr = c_null_ptr, cbsr = c_null_ptr, ccsr = c_null_ptr
  type(c_ptr) :: csc = c_null_ptr, ccsc = c_null_ptr, ell = c_null_ptr
  type(c_ptr) :: bell = c_null_ptr, cbell = c_null_ptr, sell = c_null_ptr, csell = c_null_ptr
  type(c_ptr) :: dnv = c_null_ptr, dnm = c_null_ptr, scal = c_null_ptr, g_val = c_null_ptr
  integer(c_int64_t) :: g_size
  integer(kind(rocsparse_datatype_f16_r)) :: g_dt
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_spmat_create_destroy' (Fortran 2003 interfaces) - "

  h_int = (/(i, i = 0, 15)/)
  h_val = 1.0d0

  call hipCheck(hipMalloc(d_int, int(16*4, c_size_t)))
  call hipCheck(hipMalloc(d_aos, int(8*4, c_size_t)))
  call hipCheck(hipMalloc(d_sell, int(3*4, c_size_t)))
  call hipCheck(hipMalloc(d_val, int(16*8, c_size_t)))
  call hipCheck(hipMemcpy(d_int, c_loc(h_int(1)), int(16*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_aos, c_loc(h_aos(1)), int(8*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_sell, c_loc(h_sell(1)), int(3*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val, c_loc(h_val(1)), int(16*8, c_size_t), hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))

  ! HYB matrix: an empty container filled later by csr2hyb.
  call rocsparseCheck(rocsparse_create_hyb_mat(hyb))
  call check_not_null(hyb, "rocsparse_create_hyb_mat")

  ! Const sparse vector of size 4 with 4 entries.
  call rocsparseCheck(rocsparse_create_const_spvec_descr(spv, n, nnz, d_int, d_val, &
       rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_not_null(spv, "rocsparse_create_const_spvec_descr")

  ! Const COO: row and column indices are both 0,1,2,3.
  call rocsparseCheck(rocsparse_create_const_coo_descr(coo, n, n, nnz, d_int, d_int, d_val, &
       rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_format(coo, rocsparse_format_coo, "rocsparse_create_const_coo_descr")

  ! COO AoS: interleaved (row, col) pairs.
  call rocsparseCheck(rocsparse_create_coo_aos_descr(aos, n, n, nnz, d_aos, d_val, &
       rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_format(aos, rocsparse_format_coo_aos, "rocsparse_create_coo_aos_descr")

  ! BSR: 2x2 block rows and columns of 2x2 blocks, block diagonal.
  call rocsparseCheck(rocsparse_create_bsr_descr(bsr, 2_c_int64_t, 2_c_int64_t, 2_c_int64_t, &
       rocsparse_direction_row, 2_c_int64_t, d_int, d_int, d_val, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_format(bsr, rocsparse_format_bsr, "rocsparse_create_bsr_descr")
  call rocsparseCheck(rocsparse_create_const_bsr_descr(cbsr, 2_c_int64_t, 2_c_int64_t, 2_c_int64_t, &
       rocsparse_direction_row, 2_c_int64_t, d_int, d_int, d_val, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_format(cbsr, rocsparse_format_bsr, "rocsparse_create_const_bsr_descr")

  ! Const CSR, then CSC and const CSC.
  call rocsparseCheck(rocsparse_create_const_csr_descr(ccsr, n, n, nnz, d_int, d_int, d_val, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_format(ccsr, rocsparse_format_csr, "rocsparse_create_const_csr_descr")
  call rocsparseCheck(rocsparse_create_csc_descr(csc, n, n, nnz, d_int, d_int, d_val, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_format(csc, rocsparse_format_csc, "rocsparse_create_csc_descr")
  call rocsparseCheck(rocsparse_create_const_csc_descr(ccsc, n, n, nnz, d_int, d_int, d_val, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_format(ccsc, rocsparse_format_csc, "rocsparse_create_const_csc_descr")

  ! ELL of width 1.
  call rocsparseCheck(rocsparse_create_ell_descr(ell, n, n, d_int, d_val, 1_c_int64_t, &
       rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_format(ell, rocsparse_format_ell, "rocsparse_create_ell_descr")

  ! Blocked ELL: 2x2 blocks, 2 columns per row, block column indices 0,1.
  call rocsparseCheck(rocsparse_create_bell_descr(bell, n, n, rocsparse_direction_row, 2_c_int64_t, 2_c_int64_t, &
       d_int, d_val, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_format(bell, rocsparse_format_bell, "rocsparse_create_bell_descr")
  call rocsparseCheck(rocsparse_create_const_bell_descr(cbell, n, n, rocsparse_direction_row, 2_c_int64_t, &
       2_c_int64_t, d_int, d_val, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_format(cbell, rocsparse_format_bell, "rocsparse_create_const_bell_descr")

  ! SELL: slices of 2 rows of width 1, slice offsets 0,2,4, column indices 0,1,2,3.
  call rocsparseCheck(rocsparse_create_sell_descr(sell, n, n, nnz, 2_c_int64_t, 4_c_int64_t, d_sell, d_int, d_val, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_format(sell, rocsparse_format_sell, "rocsparse_create_sell_descr")
  call rocsparseCheck(rocsparse_create_const_sell_descr(csell, n, n, nnz, 2_c_int64_t, 4_c_int64_t, d_sell, d_int, &
       d_val, rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call check_format(csell, rocsparse_format_sell, "rocsparse_create_const_sell_descr")

  ! Const dense vector of size 4 and const 4x4 column-major dense matrix.
  call rocsparseCheck(rocsparse_create_const_dnvec_descr(dnv, n, d_val, rocsparse_datatype_f64_r))
  call check_not_null(dnv, "rocsparse_create_const_dnvec_descr")
  call rocsparseCheck(rocsparse_create_const_dnmat_descr(dnm, n, n, n, d_val, rocsparse_datatype_f64_r, &
       rocsparse_order_column))
  call check_not_null(dnm, "rocsparse_create_const_dnmat_descr")

  ! Read-only scalar descriptor over a host value: size 1, same pointer back.
  call rocsparseCheck(rocsparse_dnvec_descr_create_scalar(handle, scal, rocsparse_pointer_mode_host, &
       rocsparse_datatype_f64_r, c_loc(h_alpha), c_null_ptr))
  call check_not_null(scal, "rocsparse_dnvec_descr_create_scalar")
  g_size = -1
  g_dt = -1
  call rocsparseCheck(rocsparse_const_dnvec_get(scal, g_size, g_val, g_dt))
  if (g_size /= 1 .or. g_dt /= rocsparse_datatype_f64_r .or. .not. c_associated(g_val, c_loc(h_alpha))) then
    write(*,*) "FAILED! rocsparse_dnvec_descr_create_scalar: size ", g_size, " datatype ", g_dt
    call exit(1)
  end if

  call rocsparseCheck(rocsparse_destroy_dnvec_descr(scal))
  call rocsparseCheck(rocsparse_destroy_dnmat_descr(dnm))
  call rocsparseCheck(rocsparse_destroy_dnvec_descr(dnv))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(csell))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(sell))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(cbell))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(bell))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(ell))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(ccsc))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(csc))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(ccsr))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(cbsr))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(bsr))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(aos))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(coo))
  call rocsparseCheck(rocsparse_destroy_spvec_descr(spv))
  call rocsparseCheck(rocsparse_destroy_hyb_mat(hyb))
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  call hipCheck(hipFree(d_val))
  call hipCheck(hipFree(d_sell))
  call hipCheck(hipFree(d_aos))
  call hipCheck(hipFree(d_int))

  write(*,*) "PASSED!"

contains

  subroutine check_not_null(descr, what)
    type(c_ptr), intent(in) :: descr
    character(*), intent(in) :: what

    if (.not. c_associated(descr)) then
      write(*,*) "FAILED! ", what, " returned a null descriptor"
      call exit(1)
    end if
  end subroutine check_not_null

  ! Non-null descriptor whose format reads back as expected.
  subroutine check_format(descr, expected, what)
    type(c_ptr), intent(in) :: descr
    integer(kind(rocsparse_format_coo)), intent(in) :: expected
    character(*), intent(in) :: what
    integer(kind(rocsparse_format_coo)) :: fmt

    call check_not_null(descr, what)
    fmt = -1
    call rocsparseCheck(rocsparse_spmat_get_format(descr, fmt))
    if (fmt /= expected) then
      write(*,*) "FAILED! ", what, ": format ", fmt, " expected ", expected
      call exit(1)
    end if
  end subroutine check_format

end program rocsparse_spmat_create_destroy
