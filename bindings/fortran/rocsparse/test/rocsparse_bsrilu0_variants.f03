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
! rocSPARSE bsrilu0 in every precision, with the numeric boost (Fortran 2003)
!
! A is the 4x4 tridiagonal matrix stored in BSR format with 2x2 row-major
! blocks, all four blocks present (mb = 2, nnzb = 4). The block pattern is
! dense, so ILU(0) is the exact LU factorization without pivoting, and since A
! is tridiagonal the zero entries of the blocks stay zero. Each precision runs
! buffer_size -> analysis -> numeric_boost -> bsrilu0 and the in-place factors
! (unit lower L and U packed) are checked against the LU computed on the host:
!
!   1. boost disabled (enable_boost = 0, NULL pointers), then
!      rocsparse_bsrilu0_zero_pivot must report -1;
!   2. A(1,1) = 0 with the boost enabled through the routine of the precision
!      (boost_tol small, boost_val = 2): the zero pivot is replaced by 2, so the
!      factors are the LU of A with A(1,1) = 2;
!   3. same as 2 with the mixed boost routines: dsbsrilu0_numeric_boost (double
!      tolerance, float value) for sbsrilu0 and dcbsrilu0_numeric_boost (double
!      tolerance, float complex value) for cbsrilu0.
! rocsparse_bsrilu0_clear releases the analysis data after each run.
!
! Real matrices: 4 on the diagonal, 1 above, 2 below.
! Complex matrices: (4,1) on the diagonal, (1,-1) above, (2,1) below.
!!!!!!!!!!!!!!

program rocsparse_bsrilu0_variants
  use iso_c_binding
  use hip
  use rocsparse
  implicit none
  integer(c_int), parameter :: n = 4, mb = 2, nnzb = 4, bdim = 2, nval = 16
  integer(c_int), target :: hRowPtr(mb+1) = (/0, 2, 4/)
  integer(c_int), target :: hColInd(nnzb) = (/0, 1, 0, 1/)
  real(c_float), target :: tol_s = 1.0e-4, val_s = 2.0
  real(c_double), target :: tol_d = 1.0d-8, val_d = 2.0d0
  complex(c_float_complex), target :: val_c = (2.0, 0.0)
  complex(c_double_complex), target :: val_z = (2.0d0, 0.0d0)
  ! Values of the current run in BSR order (input) and the expected factors.
  complex(c_double_complex) :: hIn(nval), hExp(nval)
  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: dRowPtr = c_null_ptr, dColInd = c_null_ptr
  integer :: mode

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_bsrilu0_variants' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(dRowPtr, int(mb+1,c_size_t) * 4))
  call hipCheck(hipMalloc(dColInd, int(nnzb,c_size_t) * 4))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(mb+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnzb,c_size_t) * 4, hipMemcpyHostToDevice))
  call rocsparseCheck(rocsparse_create_handle(handle))

  do mode = 0, 2
     call setup(.false., mode)
     call run_s(mode)
     if (mode < 2) call run_d(mode)
  end do
  do mode = 0, 2
     call setup(.true., mode)
     call run_c(mode)
     if (mode < 2) call run_z(mode)
  end do

  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dColInd))
  write(*,*) "PASSED!"

contains

  ! Position (1-based) of A(i,j) in the BSR value array.
  integer function bidx(i, j)
    integer, intent(in) :: i, j
    bidx = (((i-1)/bdim)*mb + (j-1)/bdim) * bdim*bdim + mod(i-1,bdim)*bdim + mod(j-1,bdim) + 1
  end function bidx

  ! Fill hIn with A (A(1,1) = 0 when mode > 0) and hExp with the LU of A
  ! (A(1,1) = 2 when mode > 0).
  subroutine setup(cplx, mode)
    logical, intent(in) :: cplx
    integer, intent(in) :: mode
    complex(c_double_complex) :: a(n,n)
    integer :: i, j, k

    a = (0.0d0, 0.0d0)
    do i = 1, n
       if (cplx) then
          a(i,i) = (4.0d0, 1.0d0)
          if (i < n) a(i,i+1) = (1.0d0, -1.0d0)
          if (i > 1) a(i,i-1) = (2.0d0, 1.0d0)
       else
          a(i,i) = (4.0d0, 0.0d0)
          if (i < n) a(i,i+1) = (1.0d0, 0.0d0)
          if (i > 1) a(i,i-1) = (2.0d0, 0.0d0)
       end if
    end do
    if (mode > 0) a(1,1) = (0.0d0, 0.0d0)
    do j = 1, n
       do i = 1, n
          hIn(bidx(i,j)) = a(i,j)
       end do
    end do
    if (mode > 0) a(1,1) = (2.0d0, 0.0d0)
    do k = 1, n
       do i = k+1, n
          a(i,k) = a(i,k) / a(k,k)
          do j = k+1, n
             a(i,j) = a(i,j) - a(i,k)*a(k,j)
          end do
       end do
    end do
    do j = 1, n
       do i = 1, n
          hExp(bidx(i,j)) = a(i,j)
       end do
    end do
  end subroutine setup

  subroutine check_vals(hOut, tol, label)
    complex(c_double_complex), intent(in) :: hOut(nval)
    real(c_double), intent(in) :: tol
    character(*), intent(in) :: label
    integer :: i

    do i = 1, nval
       if (abs(hOut(i) - hExp(i)) > tol) then
          write(*,*) "FAILED! ", label, ": val(", i, ") = ", hOut(i), " expected ", hExp(i)
          call exit(1)
       end if
    end do
  end subroutine check_vals

  ! After a run without boost no zero pivot must be reported.
  subroutine check_no_zero_pivot(info, label)
    type(c_ptr), intent(in) :: info
    character(*), intent(in) :: label
    integer(c_int), target :: pos

    pos = -2
    call rocsparseCheck(rocsparse_bsrilu0_zero_pivot(handle, info, c_loc(pos)))
    if (pos /= -1) then
       write(*,*) "FAILED! ", label, ": zero pivot at ", pos, " expected -1"
       call exit(1)
    end if
  end subroutine check_no_zero_pivot

  subroutine run_s(mode)
    integer, intent(in) :: mode
    real(c_float), target :: hVal(nval)
    type(c_ptr) :: descr, info, dVal, dBuf
    integer(c_size_t), target :: bufSize

    hVal = real(hIn, c_float)
    call hipCheck(hipMalloc(dVal, int(nval,c_size_t) * 4))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nval,c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_descr(descr))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_sbsrilu0_buffer_size(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_sbsrilu0_analysis(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    if (mode == 0) then
       call rocsparseCheck(rocsparse_sbsrilu0_numeric_boost(handle, info, 0, c_null_ptr, c_null_ptr))
    else if (mode == 1) then
       call rocsparseCheck(rocsparse_sbsrilu0_numeric_boost(handle, info, 1, c_loc(tol_s), c_loc(val_s)))
    else
       call rocsparseCheck(rocsparse_dsbsrilu0_numeric_boost(handle, info, 1, c_loc(tol_d), c_loc(val_s)))
    end if
    call rocsparseCheck(rocsparse_sbsrilu0(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nval,c_size_t) * 4, hipMemcpyDeviceToHost))
    call check_vals(cmplx(hVal, 0.0, c_double_complex), 1.0d-4, "sbsrilu0")
    if (mode == 0) call check_no_zero_pivot(info, "sbsrilu0")
    call rocsparseCheck(rocsparse_bsrilu0_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBuf))
  end subroutine run_s

  subroutine run_d(mode)
    integer, intent(in) :: mode
    real(c_double), target :: hVal(nval)
    type(c_ptr) :: descr, info, dVal, dBuf
    integer(c_size_t), target :: bufSize

    hVal = real(hIn, c_double)
    call hipCheck(hipMalloc(dVal, int(nval,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nval,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_descr(descr))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_dbsrilu0_buffer_size(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_dbsrilu0_analysis(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    if (mode == 0) then
       call rocsparseCheck(rocsparse_dbsrilu0_numeric_boost(handle, info, 0, c_null_ptr, c_null_ptr))
    else
       call rocsparseCheck(rocsparse_dbsrilu0_numeric_boost(handle, info, 1, c_loc(tol_d), c_loc(val_d)))
    end if
    call rocsparseCheck(rocsparse_dbsrilu0(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nval,c_size_t) * 8, hipMemcpyDeviceToHost))
    call check_vals(cmplx(hVal, 0.0d0, c_double_complex), 1.0d-12, "dbsrilu0")
    if (mode == 0) call check_no_zero_pivot(info, "dbsrilu0")
    call rocsparseCheck(rocsparse_bsrilu0_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBuf))
  end subroutine run_d

  subroutine run_c(mode)
    integer, intent(in) :: mode
    complex(c_float_complex), target :: hVal(nval)
    type(c_ptr) :: descr, info, dVal, dBuf
    integer(c_size_t), target :: bufSize

    hVal = cmplx(hIn, kind=c_float_complex)
    call hipCheck(hipMalloc(dVal, int(nval,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nval,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_descr(descr))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_cbsrilu0_buffer_size(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_cbsrilu0_analysis(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    if (mode == 0) then
       call rocsparseCheck(rocsparse_cbsrilu0_numeric_boost(handle, info, 0, c_null_ptr, c_null_ptr))
    else if (mode == 1) then
       call rocsparseCheck(rocsparse_cbsrilu0_numeric_boost(handle, info, 1, c_loc(tol_s), c_loc(val_c)))
    else
       call rocsparseCheck(rocsparse_dcbsrilu0_numeric_boost(handle, info, 1, c_loc(tol_d), c_loc(val_c)))
    end if
    call rocsparseCheck(rocsparse_cbsrilu0(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nval,c_size_t) * 8, hipMemcpyDeviceToHost))
    call check_vals(cmplx(hVal, kind=c_double_complex), 1.0d-4, "cbsrilu0")
    if (mode == 0) call check_no_zero_pivot(info, "cbsrilu0")
    call rocsparseCheck(rocsparse_bsrilu0_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBuf))
  end subroutine run_c

  subroutine run_z(mode)
    integer, intent(in) :: mode
    complex(c_double_complex), target :: hVal(nval)
    type(c_ptr) :: descr, info, dVal, dBuf
    integer(c_size_t), target :: bufSize

    hVal = hIn
    call hipCheck(hipMalloc(dVal, int(nval,c_size_t) * 16))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nval,c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_descr(descr))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_zbsrilu0_buffer_size(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_zbsrilu0_analysis(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    if (mode == 0) then
       call rocsparseCheck(rocsparse_zbsrilu0_numeric_boost(handle, info, 0, c_null_ptr, c_null_ptr))
    else
       call rocsparseCheck(rocsparse_zbsrilu0_numeric_boost(handle, info, 1, c_loc(tol_d), c_loc(val_z)))
    end if
    call rocsparseCheck(rocsparse_zbsrilu0(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nval,c_size_t) * 16, hipMemcpyDeviceToHost))
    call check_vals(hVal, 1.0d-12, "zbsrilu0")
    if (mode == 0) call check_no_zero_pivot(info, "zbsrilu0")
    call rocsparseCheck(rocsparse_bsrilu0_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBuf))
  end subroutine run_z

end program rocsparse_bsrilu0_variants
