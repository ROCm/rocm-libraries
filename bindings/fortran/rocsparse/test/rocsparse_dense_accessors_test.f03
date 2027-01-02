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
! rocSPARSE dense vector, dense matrix and sparse vector accessors (Fortran 2003)
!
! Builds a dense vector of size 4, a 4x4 column-major dense matrix and a sparse
! vector with 4 entries over one value buffer, moves their values to a second
! buffer with the *_set_values routines, and checks that the plain and const
! getters return the second buffer, the sizes, leading dimension, order, index
! type, index base and data type. The strided batch setters of the dense
! vector and matrix are read back with their getters.
!!!!!!!!!!!!!!

program rocsparse_dense_accessors_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int64_t), parameter :: n = 4, nnz = 4

  integer(c_int), target :: h_ind(4) = (/1, 2, 3, 4/)
  real(c_double), target :: h_val(16)
  type(c_ptr) :: d_ind = c_null_ptr, da_val = c_null_ptr, db_val = c_null_ptr
  type(c_ptr) :: dnv = c_null_ptr, dnm = c_null_ptr, spv = c_null_ptr
  type(c_ptr) :: p1, p2
  integer(c_int64_t), target :: rows, cols, ld, stride
  integer(c_int), target :: t1, base, dtype, order, batch

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_dense_accessors_test' (Fortran 2003 interfaces) - "

  h_val = 1.0d0

  call hipCheck(hipMalloc(d_ind, int(4*4, c_size_t)))
  call hipCheck(hipMalloc(da_val, int(16*8, c_size_t)))
  call hipCheck(hipMalloc(db_val, int(16*8, c_size_t)))
  call hipCheck(hipMemcpy(d_ind, c_loc(h_ind(1)), int(4*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(da_val, c_loc(h_val(1)), int(16*8, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(db_val, c_loc(h_val(1)), int(16*8, c_size_t), hipMemcpyHostToDevice))

  ! Dense vector.
  call rocsparseCheck(rocsparse_create_dnvec_descr(dnv, n, da_val, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_dnvec_set_values(dnv, db_val))
  p1 = c_null_ptr
  call rocsparseCheck(rocsparse_dnvec_get_values(dnv, p1))
  call check_ptr(p1, db_val, "rocsparse_dnvec_get_values")
  p1 = c_null_ptr
  call rocsparseCheck(rocsparse_const_dnvec_get_values(dnv, p1))
  call check_ptr(p1, db_val, "rocsparse_const_dnvec_get_values")
  call rocsparseCheck(rocsparse_dnvec_set_strided_batch(dnv, 2, n))
  batch = -1
  stride = -1
  call rocsparseCheck(rocsparse_dnvec_get_strided_batch(dnv, c_loc(batch), c_loc(stride)))
  call check_int(batch, 2, "rocsparse_dnvec_get_strided_batch batch_count")
  call check_i64(stride, n, "rocsparse_dnvec_get_strided_batch batch_stride")

  ! 4x4 column-major dense matrix with leading dimension 4.
  call rocsparseCheck(rocsparse_create_dnmat_descr(dnm, n, n, n, da_val, rocsparse_datatype_f64_r, &
       rocsparse_order_column))
  call rocsparseCheck(rocsparse_dnmat_set_values(dnm, db_val))
  call reset()
  call rocsparseCheck(rocsparse_dnmat_get(dnm, c_loc(rows), c_loc(cols), c_loc(ld), p1, c_loc(dtype), c_loc(order)))
  call check_i64(rows, n, "rocsparse_dnmat_get rows")
  call check_i64(cols, n, "rocsparse_dnmat_get cols")
  call check_i64(ld, n, "rocsparse_dnmat_get ld")
  call check_ptr(p1, db_val, "rocsparse_dnmat_get values")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_dnmat_get data_type")
  call check_int(order, rocsparse_order_column, "rocsparse_dnmat_get order")
  call reset()
  call rocsparseCheck(rocsparse_const_dnmat_get(dnm, c_loc(rows), c_loc(cols), c_loc(ld), p1, c_loc(dtype), &
       c_loc(order)))
  call check_i64(rows, n, "rocsparse_const_dnmat_get rows")
  call check_i64(ld, n, "rocsparse_const_dnmat_get ld")
  call check_ptr(p1, db_val, "rocsparse_const_dnmat_get values")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_const_dnmat_get data_type")
  call check_int(order, rocsparse_order_column, "rocsparse_const_dnmat_get order")
  p1 = c_null_ptr
  call rocsparseCheck(rocsparse_dnmat_get_values(dnm, p1))
  call check_ptr(p1, db_val, "rocsparse_dnmat_get_values")
  p1 = c_null_ptr
  call rocsparseCheck(rocsparse_const_dnmat_get_values(dnm, p1))
  call check_ptr(p1, db_val, "rocsparse_const_dnmat_get_values")
  ! Batch of 2 matrices, stride ld*cols.
  call rocsparseCheck(rocsparse_dnmat_set_strided_batch(dnm, 2, n*n))
  batch = -1
  stride = -1
  call rocsparseCheck(rocsparse_dnmat_get_strided_batch(dnm, c_loc(batch), c_loc(stride)))
  call check_int(batch, 2, "rocsparse_dnmat_get_strided_batch batch_count")
  call check_i64(stride, n*n, "rocsparse_dnmat_get_strided_batch batch_stride")

  ! Sparse vector of size 4 with 4 entries, one-based indices 1..4.
  call rocsparseCheck(rocsparse_create_spvec_descr(spv, n, nnz, d_ind, da_val, &
       rocsparse_indextype_i32, rocsparse_index_base_one, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_spvec_set_values(spv, db_val))
  p1 = c_null_ptr
  call rocsparseCheck(rocsparse_spvec_get_values(spv, p1))
  call check_ptr(p1, db_val, "rocsparse_spvec_get_values")
  p1 = c_null_ptr
  call rocsparseCheck(rocsparse_const_spvec_get_values(spv, p1))
  call check_ptr(p1, db_val, "rocsparse_const_spvec_get_values")
  base = -1
  call rocsparseCheck(rocsparse_spvec_get_index_base(spv, c_loc(base)))
  call check_int(base, rocsparse_index_base_one, "rocsparse_spvec_get_index_base")
  call reset()
  call rocsparseCheck(rocsparse_const_spvec_get(spv, c_loc(rows), c_loc(cols), p1, p2, c_loc(t1), c_loc(base), &
       c_loc(dtype)))
  call check_i64(rows, n, "rocsparse_const_spvec_get size")
  call check_i64(cols, nnz, "rocsparse_const_spvec_get nnz")
  call check_ptr(p1, d_ind, "rocsparse_const_spvec_get indices")
  call check_ptr(p2, db_val, "rocsparse_const_spvec_get values")
  call check_int(t1, rocsparse_indextype_i32, "rocsparse_const_spvec_get idx_type")
  call check_int(base, rocsparse_index_base_one, "rocsparse_const_spvec_get idx_base")
  call check_int(dtype, rocsparse_datatype_f64_r, "rocsparse_const_spvec_get data_type")

  call rocsparseCheck(rocsparse_destroy_spvec_descr(spv))
  call rocsparseCheck(rocsparse_destroy_dnmat_descr(dnm))
  call rocsparseCheck(rocsparse_destroy_dnvec_descr(dnv))
  call hipCheck(hipFree(db_val))
  call hipCheck(hipFree(da_val))
  call hipCheck(hipFree(d_ind))

  write(*,*) "PASSED!"

contains

  ! Poison every output before a getter call.
  subroutine reset()
    rows = -1
    cols = -1
    ld = -1
    t1 = -1
    base = -1
    dtype = -1
    order = -1
    p1 = c_null_ptr
    p2 = c_null_ptr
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

end program rocsparse_dense_accessors_test
