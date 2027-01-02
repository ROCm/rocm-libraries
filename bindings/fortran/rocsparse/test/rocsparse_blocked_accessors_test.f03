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
! rocSPARSE ELL, BSR, blocked ELL and SELL descriptor accessors (Fortran 2003)
!
! Builds ELL, BSR and blocked ELL descriptors of a 4x4 diagonal matrix (2x2
! blocks) over one set of device buffers, moves them to a second set with the
! *_set_pointers routines, and checks that the plain and const getters return
! the second set, the sizes, block direction and dimension, index types,
! index base and data type. The SELL getters read back the creation
! arguments, and the ELL strided batch setter is read back as a batch count.
!!!!!!!!!!!!!!

program rocsparse_blocked_accessors_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int64_t), parameter :: n = 4, nnz = 4

  integer(c_int), target :: h_int(16), h_sell(3) = (/0, 2, 4/)
  real(c_double), target :: h_val(16)
  type(c_ptr) :: da_int = c_null_ptr, da_val = c_null_ptr, d_sell = c_null_ptr
  type(c_ptr) :: db_int = c_null_ptr, db_val = c_null_ptr
  type(c_ptr) :: ell = c_null_ptr, bsr = c_null_ptr, bell = c_null_ptr, sell = c_null_ptr
  type(c_ptr) :: p1, p2, p3
  integer(c_int64_t), target :: rows, cols, nz, s1, s2
  integer(c_int), target :: dir, t1, t2, base, dtype, batch
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_blocked_accessors_test' (Fortran 2003 interfaces) - "

  h_int = (/(i, i = 0, 15)/)
  h_val = 1.0d0

  call hipCheck(hipMalloc(da_int, int(16*4, c_size_t)))
  call hipCheck(hipMalloc(db_int, int(16*4, c_size_t)))
  call hipCheck(hipMalloc(d_sell, int(3*4, c_size_t)))
  call hipCheck(hipMalloc(da_val, int(16*8, c_size_t)))
  call hipCheck(hipMalloc(db_val, int(16*8, c_size_t)))
  call hipCheck(hipMemcpy(da_int, c_loc(h_int(1)), int(16*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(db_int, c_loc(h_int(1)), int(16*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_sell, c_loc(h_sell(1)), int(3*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(da_val, c_loc(h_val(1)), int(16*8, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(db_val, c_loc(h_val(1)), int(16*8, c_size_t), hipMemcpyHostToDevice))

  ! ELL of width 1.
  call rocsparseCheck(rocsparse_create_ell_descr(ell, n, n, da_int, da_val, 1_c_int64_t, &
       rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_ell_set_pointers(ell, db_int, db_val))
  call reset()
  call rocsparseCheck(rocsparse_ell_get(ell, c_loc(rows), c_loc(cols), p1, p2, c_loc(s1), &
       c_loc(t1), c_loc(base), c_loc(dtype)))
  call check_i64(rows, n, "rocsparse_ell_get rows")
  call check_i64(cols, n, "rocsparse_ell_get cols")
  call check_ptr(p1, db_int, "rocsparse_ell_get col_ind")
  call check_ptr(p2, db_val, "rocsparse_ell_get val")
  call check_i64(s1, 1_c_int64_t, "rocsparse_ell_get width")
  call check_int(t1, rocsparse_indextype_i32, "rocsparse_ell_get idx_type")
  call check_int(base, rocsparse_index_base_zero, "rocsparse_ell_get idx_base")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_ell_get data_type")
  call reset()
  call rocsparseCheck(rocsparse_const_ell_get(ell, c_loc(rows), c_loc(cols), p1, p2, c_loc(s1), &
       c_loc(t1), c_loc(base), c_loc(dtype)))
  call check_i64(rows, n, "rocsparse_const_ell_get rows")
  call check_ptr(p1, db_int, "rocsparse_const_ell_get col_ind")
  call check_ptr(p2, db_val, "rocsparse_const_ell_get val")
  call check_i64(s1, 1_c_int64_t, "rocsparse_const_ell_get width")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_const_ell_get data_type")
  ! Batch of 2 ELL matrices, stride width*rows.
  call rocsparseCheck(rocsparse_ell_set_strided_batch(ell, 2, n))
  batch = -1
  call rocsparseCheck(rocsparse_spmat_get_strided_batch(ell, c_loc(batch)))
  call check_int(batch, 2, "rocsparse_ell_set_strided_batch")

  ! BSR: 2x2 block diagonal of 2x2 blocks stored column by column.
  call rocsparseCheck(rocsparse_create_bsr_descr(bsr, 2_c_int64_t, 2_c_int64_t, 2_c_int64_t, &
       rocsparse_direction_column, 2_c_int64_t, da_int, da_int, da_val, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_bsr_set_pointers(bsr, db_int, db_int, db_val))
  call reset()
  call rocsparseCheck(rocsparse_bsr_get(bsr, c_loc(rows), c_loc(cols), c_loc(nz), c_loc(dir), c_loc(s1), &
       p1, p2, p3, c_loc(t1), c_loc(t2), c_loc(base), c_loc(dtype)))
  call check_i64(rows, 2_c_int64_t, "rocsparse_bsr_get brows")
  call check_i64(cols, 2_c_int64_t, "rocsparse_bsr_get bcols")
  call check_i64(nz, 2_c_int64_t, "rocsparse_bsr_get bnnz")
  call check_int(dir, rocsparse_direction_column, "rocsparse_bsr_get block_dir")
  call check_i64(s1, 2_c_int64_t, "rocsparse_bsr_get block_dim")
  call check_ptr(p1, db_int, "rocsparse_bsr_get row_ptr")
  call check_ptr(p2, db_int, "rocsparse_bsr_get col_ind")
  call check_ptr(p3, db_val, "rocsparse_bsr_get val")
  call check_int(t1, rocsparse_indextype_i32, "rocsparse_bsr_get row_ptr_type")
  call check_int(t2, rocsparse_indextype_i32, "rocsparse_bsr_get col_ind_type")
  call check_int(base, rocsparse_index_base_zero, "rocsparse_bsr_get idx_base")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_bsr_get data_type")
  call reset()
  call rocsparseCheck(rocsparse_const_bsr_get(bsr, c_loc(rows), c_loc(cols), c_loc(nz), c_loc(dir), c_loc(s1), &
       p1, p2, p3, c_loc(t1), c_loc(t2), c_loc(base), c_loc(dtype)))
  call check_i64(nz, 2_c_int64_t, "rocsparse_const_bsr_get bnnz")
  call check_int(dir, rocsparse_direction_column, "rocsparse_const_bsr_get block_dir")
  call check_i64(s1, 2_c_int64_t, "rocsparse_const_bsr_get block_dim")
  call check_ptr(p1, db_int, "rocsparse_const_bsr_get row_ptr")
  call check_ptr(p3, db_val, "rocsparse_const_bsr_get val")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_const_bsr_get data_type")

  ! Blocked ELL: 2x2 blocks, 2 columns per block row.
  call rocsparseCheck(rocsparse_create_bell_descr(bell, n, n, rocsparse_direction_row, 2_c_int64_t, 2_c_int64_t, &
       da_int, da_val, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_bell_set_pointers(bell, db_int, db_val))
  call reset()
  call rocsparseCheck(rocsparse_bell_get(bell, c_loc(rows), c_loc(cols), c_loc(dir), c_loc(s1), c_loc(s2), &
       p1, p2, c_loc(t1), c_loc(base), c_loc(dtype)))
  call check_i64(rows, n, "rocsparse_bell_get rows")
  call check_i64(cols, n, "rocsparse_bell_get cols")
  call check_int(dir, rocsparse_direction_row, "rocsparse_bell_get block_dir")
  call check_i64(s1, 2_c_int64_t, "rocsparse_bell_get block_dim")
  call check_i64(s2, 2_c_int64_t, "rocsparse_bell_get ell_cols")
  call check_ptr(p1, db_int, "rocsparse_bell_get col_ind")
  call check_ptr(p2, db_val, "rocsparse_bell_get val")
  call check_int(t1, rocsparse_indextype_i32, "rocsparse_bell_get idx_type")
  call check_int(base, rocsparse_index_base_zero, "rocsparse_bell_get idx_base")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_bell_get data_type")
  call reset()
  call rocsparseCheck(rocsparse_const_bell_get(bell, c_loc(rows), c_loc(cols), c_loc(dir), c_loc(s1), c_loc(s2), &
       p1, p2, c_loc(t1), c_loc(base), c_loc(dtype)))
  call check_i64(rows, n, "rocsparse_const_bell_get rows")
  call check_i64(s2, 2_c_int64_t, "rocsparse_const_bell_get ell_cols")
  call check_ptr(p1, db_int, "rocsparse_const_bell_get col_ind")
  call check_ptr(p2, db_val, "rocsparse_const_bell_get val")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_const_bell_get data_type")

  ! SELL: slices of 2 rows of width 1, slice offsets 0,2,4.
  call rocsparseCheck(rocsparse_create_sell_descr(sell, n, n, nnz, 2_c_int64_t, 4_c_int64_t, d_sell, da_int, da_val, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call reset()
  call rocsparseCheck(rocsparse_sell_get(sell, c_loc(rows), c_loc(cols), c_loc(nz), c_loc(s1), c_loc(s2), &
       p1, p2, p3, c_loc(t1), c_loc(t2), c_loc(base), c_loc(dtype)))
  call check_i64(rows, n, "rocsparse_sell_get rows")
  call check_i64(cols, n, "rocsparse_sell_get cols")
  call check_i64(nz, nnz, "rocsparse_sell_get nnz")
  call check_i64(s1, 2_c_int64_t, "rocsparse_sell_get slice_size")
  call check_i64(s2, 4_c_int64_t, "rocsparse_sell_get colval_size")
  call check_ptr(p1, d_sell, "rocsparse_sell_get slice_offsets")
  call check_ptr(p2, da_int, "rocsparse_sell_get col_ind")
  call check_ptr(p3, da_val, "rocsparse_sell_get val")
  call check_int(t1, rocsparse_indextype_i32, "rocsparse_sell_get slice_offsets_type")
  call check_int(t2, rocsparse_indextype_i32, "rocsparse_sell_get col_ind_type")
  call check_int(base, rocsparse_index_base_zero, "rocsparse_sell_get idx_base")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_sell_get data_type")
  call reset()
  call rocsparseCheck(rocsparse_const_sell_get(sell, c_loc(rows), c_loc(cols), c_loc(nz), c_loc(s1), c_loc(s2), &
       p1, p2, p3, c_loc(t1), c_loc(t2), c_loc(base), c_loc(dtype)))
  call check_i64(nz, nnz, "rocsparse_const_sell_get nnz")
  call check_i64(s2, 4_c_int64_t, "rocsparse_const_sell_get colval_size")
  call check_ptr(p1, d_sell, "rocsparse_const_sell_get slice_offsets")
  call check_ptr(p3, da_val, "rocsparse_const_sell_get val")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_const_sell_get data_type")

  call rocsparseCheck(rocsparse_destroy_spmat_descr(sell))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(bell))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(bsr))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(ell))
  call hipCheck(hipFree(db_val))
  call hipCheck(hipFree(da_val))
  call hipCheck(hipFree(d_sell))
  call hipCheck(hipFree(db_int))
  call hipCheck(hipFree(da_int))

  write(*,*) "PASSED!"

contains

  ! Poison every output before a getter call.
  subroutine reset()
    rows = -1
    cols = -1
    nz = -1
    s1 = -1
    s2 = -1
    dir = -1
    t1 = -1
    t2 = -1
    base = -1
    dtype = -1
    p1 = c_null_ptr
    p2 = c_null_ptr
    p3 = c_null_ptr
  end subroutine reset

  subroutine check_i64(got, expected, what)
    integer(c_int64_t), intent(in) :: got, expected
    character(*), intent(in) :: what

    if (got /= expected) then
      write(*,*) "FAILED! ", what, " = ", got, " expected ", expected
      call exit(1)
    end if
  end subroutine check_i64

  subroutine check_int(got, expected, what)
    integer(c_int), intent(in) :: got, expected
    character(*), intent(in) :: what

    if (got /= expected) then
      write(*,*) "FAILED! ", what, " = ", got, " expected ", expected
      call exit(1)
    end if
  end subroutine check_int

  subroutine check_ptr(got, expected, what)
    type(c_ptr), intent(in) :: got, expected
    character(*), intent(in) :: what

    if (.not. c_associated(got, expected)) then
      write(*,*) "FAILED! ", what, " returned another pointer"
      call exit(1)
    end if
  end subroutine check_ptr

end program rocsparse_blocked_accessors_test
