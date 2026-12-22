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
! rocSPARSE staged preconditioners SpIC0 and SpILU0 (Fortran 2003)
!
! Each descriptor is configured with *_set_input (algorithm, compute data type,
! analysis policy), the analysis and compute stages run in place (P = A) with
! the workspace size given by *_buffer_size, and *_get_output reads back the
! singularity (must be rocsparse_singularity_none) and its position.
!
! SpIC0 on the lower part of the SPD tridiagonal matrix
!   [ 4 2 0 ]                        [ 2 0 0 ]
!   [ 2 5 2 ]  gives the exact   L = [ 1 2 0 ]   (no fill-in)
!   [ 0 2 5 ]                        [ 0 1 2 ]
! so the lower CSR values (4,2,5,2,5) become (2,1,2,1,2).
!
! SpILU0 on
!   [ 2 1 0 ]                                  [ 2 1 0 ]
!   [ 2 3 1 ]  gives the exact LU, packed as   [ 1 2 1 ]   (unit lower L)
!   [ 0 2 3 ]                                  [ 0 1 2 ]
! so the CSR values (2,1,2,3,1,2,3) become (2,1,1,2,1,1,2).
!!!!!!!!!!!!!!

program rocsparse_spic0_spilu0_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 3, nnz_l = 5, nnz_a = 7
  integer(c_int), target :: h_row_l(4) = (/0, 1, 3, 5/)
  integer(c_int), target :: h_col_l(5) = (/0, 0, 1, 1, 2/)
  real(c_double), target :: h_val_l(5) = (/4.0d0, 2.0d0, 5.0d0, 2.0d0, 5.0d0/)
  real(c_double), parameter :: exp_l(5) = (/2.0d0, 1.0d0, 2.0d0, 1.0d0, 2.0d0/)
  integer(c_int), target :: h_row_a(4) = (/0, 2, 5, 7/)
  integer(c_int), target :: h_col_a(7) = (/0, 1, 0, 1, 2, 1, 2/)
  real(c_double), target :: h_val_a(7) = (/2.0d0, 1.0d0, 2.0d0, 3.0d0, 1.0d0, 2.0d0, 3.0d0/)
  real(c_double), parameter :: exp_a(7) = (/2.0d0, 1.0d0, 1.0d0, 2.0d0, 1.0d0, 1.0d0, 2.0d0/)
  real(c_double), target :: h_out(7)

  type(c_ptr) :: d_row_l = c_null_ptr, d_col_l = c_null_ptr, d_val_l = c_null_ptr
  type(c_ptr) :: d_row_a = c_null_ptr, d_col_a = c_null_ptr, d_val_a = c_null_ptr
  type(c_ptr) :: d_buf = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, matL = c_null_ptr, matA = c_null_ptr
  type(c_ptr) :: ic0 = c_null_ptr, ilu0 = c_null_ptr

  integer(kind(rocsparse_spic0_alg_default)), target :: ic0_alg = rocsparse_spic0_alg_default
  integer(kind(rocsparse_spilu0_alg_default)), target :: ilu0_alg = rocsparse_spilu0_alg_default
  integer(kind(rocsparse_datatype_f64_r)), target :: dt = rocsparse_datatype_f64_r
  integer(kind(rocsparse_analysis_policy_reuse)), target :: apol = rocsparse_analysis_policy_reuse
  integer(kind(rocsparse_singularity_none)), target :: sing
  integer(c_int64_t), target :: sing_pos
  integer(c_size_t) :: buf_size
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_spic0_spilu0_test' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(d_row_l, int(m+1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_col_l, int(nnz_l, c_size_t) * 4))
  call hipCheck(hipMalloc(d_val_l, int(nnz_l, c_size_t) * 8))
  call hipCheck(hipMalloc(d_row_a, int(m+1, c_size_t) * 4))
  call hipCheck(hipMalloc(d_col_a, int(nnz_a, c_size_t) * 4))
  call hipCheck(hipMalloc(d_val_a, int(nnz_a, c_size_t) * 8))
  call hipCheck(hipMemcpy(d_row_l, c_loc(h_row_l(1)), int(m+1, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_col_l, c_loc(h_col_l(1)), int(nnz_l, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val_l, c_loc(h_val_l(1)), int(nnz_l, c_size_t) * 8, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_row_a, c_loc(h_row_a(1)), int(m+1, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_col_a, c_loc(h_col_a(1)), int(nnz_a, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val_a, c_loc(h_val_a(1)), int(nnz_a, c_size_t) * 8, hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_host))
  call rocsparseCheck(rocsparse_create_csr_descr(matL, int(m, c_int64_t), int(m, c_int64_t), int(nnz_l, c_int64_t), &
       d_row_l, d_col_l, d_val_l, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_csr_descr(matA, int(m, c_int64_t), int(m, c_int64_t), int(nnz_a, c_int64_t), &
       d_row_a, d_col_a, d_val_a, rocsparse_indextype_i32, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))

  ! SpIC0
  call rocsparseCheck(rocsparse_spic0_descr_create(handle, ic0))
  call rocsparseCheck(rocsparse_spic0_set_input(handle, ic0, rocsparse_spic0_input_alg, &
       c_loc(ic0_alg), int(c_sizeof(ic0_alg), c_size_t)))
  call rocsparseCheck(rocsparse_spic0_set_input(handle, ic0, rocsparse_spic0_input_compute_datatype, &
       c_loc(dt), int(c_sizeof(dt), c_size_t)))
  call rocsparseCheck(rocsparse_spic0_set_input(handle, ic0, rocsparse_spic0_input_analysis_policy, &
       c_loc(apol), int(c_sizeof(apol), c_size_t)))
  call rocsparseCheck(rocsparse_spic0_buffer_size(handle, ic0, matL, matL, rocsparse_spic0_stage_analysis, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_spic0(handle, ic0, matL, matL, rocsparse_spic0_stage_analysis, buf_size, d_buf))
  call free_buf()
  call rocsparseCheck(rocsparse_spic0_buffer_size(handle, ic0, matL, matL, rocsparse_spic0_stage_compute, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_spic0(handle, ic0, matL, matL, rocsparse_spic0_stage_compute, buf_size, d_buf))
  call hipCheck(hipDeviceSynchronize())
  call free_buf()
  sing = -1
  call rocsparseCheck(rocsparse_spic0_get_output(handle, ic0, rocsparse_spic0_output_singularity, &
       c_loc(sing), int(c_sizeof(sing), c_size_t)))
  call rocsparseCheck(rocsparse_spic0_get_output(handle, ic0, rocsparse_spic0_output_singularity_position, &
       c_loc(sing_pos), int(c_sizeof(sing_pos), c_size_t)))
  call hipCheck(hipDeviceSynchronize())
  if (sing /= rocsparse_singularity_none) then
    write(*,*) "FAILED! rocsparse_spic0 singularity ", sing, " at ", sing_pos
    call exit(1)
  end if
  call hipCheck(hipMemcpy(c_loc(h_out(1)), d_val_l, int(nnz_l, c_size_t) * 8, hipMemcpyDeviceToHost))
  do i = 1, nnz_l
    if (abs(h_out(i) - exp_l(i)) > 1.0d-12) then
      write(*,*) "FAILED! rocsparse_spic0 val(", i, ") = ", h_out(i), " expected ", exp_l(i)
      call exit(1)
    end if
  end do

  ! SpILU0
  call rocsparseCheck(rocsparse_spilu0_descr_create(handle, ilu0))
  call rocsparseCheck(rocsparse_spilu0_set_input(handle, ilu0, rocsparse_spilu0_input_alg, &
       c_loc(ilu0_alg), int(c_sizeof(ilu0_alg), c_size_t)))
  call rocsparseCheck(rocsparse_spilu0_set_input(handle, ilu0, rocsparse_spilu0_input_compute_datatype, &
       c_loc(dt), int(c_sizeof(dt), c_size_t)))
  call rocsparseCheck(rocsparse_spilu0_set_input(handle, ilu0, rocsparse_spilu0_input_analysis_policy, &
       c_loc(apol), int(c_sizeof(apol), c_size_t)))
  call rocsparseCheck(rocsparse_spilu0_buffer_size(handle, ilu0, matA, matA, rocsparse_spilu0_stage_analysis, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_spilu0(handle, ilu0, matA, matA, rocsparse_spilu0_stage_analysis, buf_size, d_buf))
  call free_buf()
  call rocsparseCheck(rocsparse_spilu0_buffer_size(handle, ilu0, matA, matA, rocsparse_spilu0_stage_compute, buf_size))
  call alloc_buf(buf_size)
  call rocsparseCheck(rocsparse_spilu0(handle, ilu0, matA, matA, rocsparse_spilu0_stage_compute, buf_size, d_buf))
  call hipCheck(hipDeviceSynchronize())
  call free_buf()
  sing = -1
  call rocsparseCheck(rocsparse_spilu0_get_output(handle, ilu0, rocsparse_spilu0_output_singularity, &
       c_loc(sing), int(c_sizeof(sing), c_size_t)))
  call rocsparseCheck(rocsparse_spilu0_get_output(handle, ilu0, rocsparse_spilu0_output_singularity_position, &
       c_loc(sing_pos), int(c_sizeof(sing_pos), c_size_t)))
  call hipCheck(hipDeviceSynchronize())
  if (sing /= rocsparse_singularity_none) then
    write(*,*) "FAILED! rocsparse_spilu0 singularity ", sing, " at ", sing_pos
    call exit(1)
  end if
  call hipCheck(hipMemcpy(c_loc(h_out(1)), d_val_a, int(nnz_a, c_size_t) * 8, hipMemcpyDeviceToHost))
  do i = 1, nnz_a
    if (abs(h_out(i) - exp_a(i)) > 1.0d-12) then
      write(*,*) "FAILED! rocsparse_spilu0 val(", i, ") = ", h_out(i), " expected ", exp_a(i)
      call exit(1)
    end if
  end do

  call rocsparseCheck(rocsparse_spilu0_descr_destroy(handle, ilu0))
  call rocsparseCheck(rocsparse_spic0_descr_destroy(handle, ic0))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matA))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matL))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(d_val_a))
  call hipCheck(hipFree(d_col_a))
  call hipCheck(hipFree(d_row_a))
  call hipCheck(hipFree(d_val_l))
  call hipCheck(hipFree(d_col_l))
  call hipCheck(hipFree(d_row_l))

  write(*,*) "PASSED!"

contains

  ! The stage routines reject a non-null buffer with a zero size, so a zero
  ! size query leaves the buffer null.
  subroutine alloc_buf(nbytes)
    integer(c_size_t), intent(in) :: nbytes

    d_buf = c_null_ptr
    if (nbytes > 0) call hipCheck(hipMalloc(d_buf, nbytes))
  end subroutine alloc_buf

  subroutine free_buf()
    if (c_associated(d_buf)) call hipCheck(hipFree(d_buf))
    d_buf = c_null_ptr
  end subroutine free_buf

end program rocsparse_spic0_spilu0_test
