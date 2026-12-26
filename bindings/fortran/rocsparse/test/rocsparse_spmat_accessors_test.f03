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
! rocSPARSE sparse matrix descriptor accessors (Fortran 2003)
!
! Builds CSR, CSC, COO and COO AoS descriptors of a 4x4 diagonal matrix over
! one set of device buffers, moves them to a second set with the
! *_set_pointers and spmat_set_values routines, and checks that every getter
! (plain and const) returns the second set, the sizes, index types, index base
! and data type. Also sets and reads back the number of non-zeros, the batch
! count of the strided batch setters and the fill mode attribute.
!!!!!!!!!!!!!!

program rocsparse_spmat_accessors_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int64_t), parameter :: n = 4, nnz = 4

  integer(c_int), target :: h_int(16), h_aos(8) = (/0, 0, 1, 1, 2, 2, 3, 3/)
  real(c_double), target :: h_val(16)
  type(c_ptr) :: da_int = c_null_ptr, da_val = c_null_ptr, da_aos = c_null_ptr
  type(c_ptr) :: db_int = c_null_ptr, db_val = c_null_ptr, db_aos = c_null_ptr
  type(c_ptr) :: csr = c_null_ptr, csc = c_null_ptr, coo = c_null_ptr, aos = c_null_ptr
  type(c_ptr) :: p1, p2, p3
  integer(c_int64_t), target :: rows, cols, nz
  integer(c_int), target :: t1, t2, base, dtype, batch, attr
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_spmat_accessors_test' (Fortran 2003 interfaces) - "

  h_int = (/(i, i = 0, 15)/)
  h_val = 1.0d0

  call hipCheck(hipMalloc(da_int, int(16*4, c_size_t)))
  call hipCheck(hipMalloc(db_int, int(16*4, c_size_t)))
  call hipCheck(hipMalloc(da_aos, int(8*4, c_size_t)))
  call hipCheck(hipMalloc(db_aos, int(8*4, c_size_t)))
  call hipCheck(hipMalloc(da_val, int(16*8, c_size_t)))
  call hipCheck(hipMalloc(db_val, int(16*8, c_size_t)))
  call hipCheck(hipMemcpy(da_int, c_loc(h_int(1)), int(16*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(db_int, c_loc(h_int(1)), int(16*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(da_aos, c_loc(h_aos(1)), int(8*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(db_aos, c_loc(h_aos(1)), int(8*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(da_val, c_loc(h_val(1)), int(16*8, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(db_val, c_loc(h_val(1)), int(16*8, c_size_t), hipMemcpyHostToDevice))

  ! CSR: values moved with spmat_set_values, then read back three ways.
  call rocsparseCheck(rocsparse_create_csr_descr(csr, n, n, nnz, da_int, da_int, da_val, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_spmat_set_values(csr, db_val))
  p1 = c_null_ptr
  call rocsparseCheck(rocsparse_spmat_get_values(csr, p1))
  call check_ptr(p1, db_val, "rocsparse_spmat_get_values")
  p1 = c_null_ptr
  call rocsparseCheck(rocsparse_const_spmat_get_values(csr, p1))
  call check_ptr(p1, db_val, "rocsparse_const_spmat_get_values")

  call reset()
  call rocsparseCheck(rocsparse_const_csr_get(csr, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, p3, &
       c_loc(t1), c_loc(t2), c_loc(base), c_loc(dtype)))
  call check_i64(rows, n, "rocsparse_const_csr_get rows")
  call check_i64(cols, n, "rocsparse_const_csr_get cols")
  call check_i64(nz, nnz, "rocsparse_const_csr_get nnz")
  call check_ptr(p1, da_int, "rocsparse_const_csr_get row_ptr")
  call check_ptr(p2, da_int, "rocsparse_const_csr_get col_ind")
  call check_ptr(p3, db_val, "rocsparse_const_csr_get val")
  call check_int(t1, rocsparse_indextype_i32, "rocsparse_const_csr_get row_ptr_type")
  call check_int(t2, rocsparse_indextype_i32, "rocsparse_const_csr_get col_ind_type")
  call check_int(base, rocsparse_index_base_zero, "rocsparse_const_csr_get idx_base")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_const_csr_get data_type")

  ! Number of non-zeros: 4 on creation, 3 after spmat_set_nnz.
  nz = -1
  call rocsparseCheck(rocsparse_spmat_get_nnz(csr, c_loc(nz)))
  call check_i64(nz, nnz, "rocsparse_spmat_get_nnz")
  call rocsparseCheck(rocsparse_spmat_set_nnz(csr, 3_c_int64_t))
  nz = -1
  call rocsparseCheck(rocsparse_spmat_get_nnz(csr, c_loc(nz)))
  call check_i64(nz, 3_c_int64_t, "rocsparse_spmat_set_nnz")
  call rocsparseCheck(rocsparse_spmat_set_nnz(csr, nnz))

  ! Batch of 2 CSR matrices: offsets stride n+1, column/value stride nnz.
  call rocsparseCheck(rocsparse_csr_set_strided_batch(csr, 2, n + 1, nnz))
  batch = -1
  call rocsparseCheck(rocsparse_spmat_get_strided_batch(csr, c_loc(batch)))
  call check_int(batch, 2, "rocsparse_csr_set_strided_batch")

  ! Fill mode attribute set to upper, read back.
  attr = rocsparse_fill_mode_upper
  call rocsparseCheck(rocsparse_spmat_set_attribute(csr, rocsparse_spmat_fill_mode, c_loc(attr), 4_c_size_t))
  attr = -1
  call rocsparseCheck(rocsparse_spmat_get_attribute(csr, rocsparse_spmat_fill_mode, c_loc(attr), 4_c_size_t))
  call check_int(attr, rocsparse_fill_mode_upper, "rocsparse_spmat_get_attribute")

  ! CSC: all three arrays moved with csc_set_pointers.
  call rocsparseCheck(rocsparse_create_csc_descr(csc, n, n, nnz, da_int, da_int, da_val, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_one, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_csc_set_pointers(csc, db_int, db_int, db_val))
  call reset()
  call rocsparseCheck(rocsparse_csc_get(csc, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, p3, &
       c_loc(t1), c_loc(t2), c_loc(base), c_loc(dtype)))
  call check_i64(rows, n, "rocsparse_csc_get rows")
  call check_i64(cols, n, "rocsparse_csc_get cols")
  call check_i64(nz, nnz, "rocsparse_csc_get nnz")
  call check_ptr(p1, db_int, "rocsparse_csc_get col_ptr")
  call check_ptr(p2, db_int, "rocsparse_csc_get row_ind")
  call check_ptr(p3, db_val, "rocsparse_csc_get val")
  call check_int(t1, rocsparse_indextype_i32, "rocsparse_csc_get col_ptr_type")
  call check_int(t2, rocsparse_indextype_i32, "rocsparse_csc_get row_ind_type")
  call check_int(base, rocsparse_index_base_one, "rocsparse_csc_get idx_base")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_csc_get data_type")
  call reset()
  call rocsparseCheck(rocsparse_const_csc_get(csc, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, p3, &
       c_loc(t1), c_loc(t2), c_loc(base), c_loc(dtype)))
  call check_i64(rows, n, "rocsparse_const_csc_get rows")
  call check_i64(nz, nnz, "rocsparse_const_csc_get nnz")
  call check_ptr(p1, db_int, "rocsparse_const_csc_get col_ptr")
  call check_ptr(p3, db_val, "rocsparse_const_csc_get val")
  call check_int(base, rocsparse_index_base_one, "rocsparse_const_csc_get idx_base")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_const_csc_get data_type")
  call rocsparseCheck(rocsparse_csc_set_strided_batch(csc, 2, n + 1, nnz))
  batch = -1
  call rocsparseCheck(rocsparse_spmat_get_strided_batch(csc, c_loc(batch)))
  call check_int(batch, 2, "rocsparse_csc_set_strided_batch")

  ! COO: arrays moved with coo_set_pointers, batch count set two ways.
  call rocsparseCheck(rocsparse_create_coo_descr(coo, n, n, nnz, da_int, da_int, da_val, &
       rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_coo_set_pointers(coo, db_int, db_int, db_val))
  call reset()
  call rocsparseCheck(rocsparse_const_coo_get(coo, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, p3, &
       c_loc(t1), c_loc(base), c_loc(dtype)))
  call check_i64(rows, n, "rocsparse_const_coo_get rows")
  call check_i64(cols, n, "rocsparse_const_coo_get cols")
  call check_i64(nz, nnz, "rocsparse_const_coo_get nnz")
  call check_ptr(p1, db_int, "rocsparse_const_coo_get row_ind")
  call check_ptr(p2, db_int, "rocsparse_const_coo_get col_ind")
  call check_ptr(p3, db_val, "rocsparse_const_coo_get val")
  call check_int(t1, rocsparse_indextype_i32, "rocsparse_const_coo_get idx_type")
  call check_int(base, rocsparse_index_base_zero, "rocsparse_const_coo_get idx_base")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_const_coo_get data_type")
  call rocsparseCheck(rocsparse_coo_set_strided_batch(coo, 2, nnz))
  batch = -1
  call rocsparseCheck(rocsparse_spmat_get_strided_batch(coo, c_loc(batch)))
  call check_int(batch, 2, "rocsparse_coo_set_strided_batch")
  call rocsparseCheck(rocsparse_spmat_set_strided_batch(coo, 3))
  batch = -1
  call rocsparseCheck(rocsparse_spmat_get_strided_batch(coo, c_loc(batch)))
  call check_int(batch, 3, "rocsparse_spmat_set_strided_batch")

  ! COO AoS: interleaved index array and values moved with coo_aos_set_pointers.
  call rocsparseCheck(rocsparse_create_coo_aos_descr(aos, n, n, nnz, da_aos, da_val, &
       rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_coo_aos_set_pointers(aos, db_aos, db_val))
  call reset()
  call rocsparseCheck(rocsparse_coo_aos_get(aos, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, &
       c_loc(t1), c_loc(base), c_loc(dtype)))
  call check_i64(rows, n, "rocsparse_coo_aos_get rows")
  call check_i64(cols, n, "rocsparse_coo_aos_get cols")
  call check_i64(nz, nnz, "rocsparse_coo_aos_get nnz")
  call check_ptr(p1, db_aos, "rocsparse_coo_aos_get ind")
  call check_ptr(p2, db_val, "rocsparse_coo_aos_get val")
  call check_int(t1, rocsparse_indextype_i32, "rocsparse_coo_aos_get idx_type")
  call check_int(base, rocsparse_index_base_zero, "rocsparse_coo_aos_get idx_base")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_coo_aos_get data_type")
  call reset()
  call rocsparseCheck(rocsparse_const_coo_aos_get(aos, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, &
       c_loc(t1), c_loc(base), c_loc(dtype)))
  call check_i64(nz, nnz, "rocsparse_const_coo_aos_get nnz")
  call check_ptr(p1, db_aos, "rocsparse_const_coo_aos_get ind")
  call check_ptr(p2, db_val, "rocsparse_const_coo_aos_get val")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_const_coo_aos_get data_type")

  call rocsparseCheck(rocsparse_destroy_spmat_descr(aos))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(coo))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(csc))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(csr))
  call hipCheck(hipFree(db_val))
  call hipCheck(hipFree(da_val))
  call hipCheck(hipFree(db_aos))
  call hipCheck(hipFree(da_aos))
  call hipCheck(hipFree(db_int))
  call hipCheck(hipFree(da_int))

  write(*,*) "PASSED!"

contains

  ! Poison every output before a getter call.
  subroutine reset()
    rows = -1
    cols = -1
    nz = -1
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

end program rocsparse_spmat_accessors_test
