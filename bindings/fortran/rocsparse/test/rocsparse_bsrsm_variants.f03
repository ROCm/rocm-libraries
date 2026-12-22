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
! rocSPARSE bsrsm for every precision (Fortran 2003)
!
! Solves A * X = B for two right-hand sides B = [b 2b] with A stored in BSR
! (2x2 blocks) with s/d/c/z bsrsm (buffer_size -> analysis -> solve) and
! checks X = [1 2] on the host.
!
!   A = [ 2 0 0 0 ]   with o = 1 for s/d and o = i for c/z, so that
!       [ o 2 0 0 ]   b = A * (1,1,1,1) is (2, 2+o, 2+o, 2+o) and every
!       [ 0 o 2 0 ]   intermediate value is exact in single precision.
!       [ 0 0 o 2 ]
! The default matrix descriptor (general, lower fill mode, non-unit
! diagonal) is used. zero_pivot must return rocsparse_status_success with
! position -1, then the analysis data is released with the clear routine.
!!!!!!!!!!!!!!

program rocsparse_bsrsm_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  ! The same 4x4 matrix in BSR with 2x2 blocks (row-major inside a block):
  ! block (0,0) = [2 0; o 2], block (1,0) = [0 o; 0 0], block (1,1) = [2 0; o 2]
  integer(c_int), parameter :: n = 4, mb = 2, nnzb = 3, bdim = 2
  integer(c_int), target :: hRowPtr(3) = (/0, 1, 3/)
  integer(c_int), target :: hColInd(3) = (/0, 0, 1/)
  integer(c_int), parameter :: nrhs = 2
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr
  type(c_ptr) :: dRowPtr = c_null_ptr, dColInd = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_bsrsm_variants' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(dRowPtr, int(mb+1, c_size_t) * 4))
  call hipCheck(hipMalloc(dColInd, int(nnzb, c_size_t) * 4))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(mb+1, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnzb, c_size_t) * 4, hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(descr))

  call test_s()
  call test_d()
  call test_c()
  call test_z()

  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dColInd))

  write(*,*) "PASSED!"

contains

  subroutine test_s()
    real(c_float), target :: hVal(12), hB(8), hX(8), alpha
    type(c_ptr) :: dVal, dB, dX, dBuf, info
    integer(c_size_t), target :: bufSize
    integer(c_int), target :: pos
    integer(c_int) :: stat, i

    hVal(1:4) = (/2.0_c_float, 0.0_c_float, 1.0_c_float, 2.0_c_float/)
    hVal(5:8) = (/0.0_c_float, 1.0_c_float, 0.0_c_float, 0.0_c_float/)
    hVal(9:12) = (/2.0_c_float, 0.0_c_float, 1.0_c_float, 2.0_c_float/)
    hB(1:4) = (/2.0_c_float, 3.0_c_float, 3.0_c_float, 3.0_c_float/)
    hB(5:8) = 2 * hB(1:4)
    alpha = 1.0_c_float
    call hipCheck(hipMalloc(dVal, int(12, c_size_t) * 4))
    call hipCheck(hipMalloc(dB, int(8, c_size_t) * 4))
    call hipCheck(hipMalloc(dX, int(8, c_size_t) * 4))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(12, c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dB, c_loc(hB(1)), int(8, c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_sbsrsm_buffer_size(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, nnzb, descr, dVal, dRowPtr, dColInd, bdim, info, &
         c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_sbsrsm_analysis(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, nnzb, descr, dVal, dRowPtr, dColInd, bdim, info, &
         rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    call rocsparseCheck(rocsparse_sbsrsm_solve(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, nnzb, c_loc(alpha), descr, dVal, dRowPtr, dColInd, bdim, &
         info, dB, n, dX, n, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    pos = -2
    stat = rocsparse_bsrsm_zero_pivot(handle, info, c_loc(pos))
    if (stat /= rocsparse_status_success .or. pos /= -1) then
      write(*,*) "FAILED! rocsparse_sbsrsm_solve zero pivot: status ", stat, " position ", pos
      call exit(1)
    end if
    call hipCheck(hipMemcpy(c_loc(hX(1)), dX, int(8, c_size_t) * 4, hipMemcpyDeviceToHost))
    ! X = [1 2] column by column
    do i = 1, 4
      if (abs(hX(i) - (1.0_c_float)) > 1.0e-5_c_float) then
        write(*,*) "FAILED! rocsparse_sbsrsm_solve column 1: entry ", i, " = ", hX(i)
        call exit(1)
      end if
    end do
    do i = 1, 4
      if (abs(hX(4+i) - (2 * 1.0_c_float)) > 1.0e-5_c_float) then
        write(*,*) "FAILED! rocsparse_sbsrsm_solve column 2: entry ", i, " = ", hX(4+i)
        call exit(1)
      end if
    end do
    call rocsparseCheck(rocsparse_bsrsm_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dBuf))
  end subroutine test_s

  subroutine test_d()
    real(c_double), target :: hVal(12), hB(8), hX(8), alpha
    type(c_ptr) :: dVal, dB, dX, dBuf, info
    integer(c_size_t), target :: bufSize
    integer(c_int), target :: pos
    integer(c_int) :: stat, i

    hVal(1:4) = (/2.0_c_double, 0.0_c_double, 1.0_c_double, 2.0_c_double/)
    hVal(5:8) = (/0.0_c_double, 1.0_c_double, 0.0_c_double, 0.0_c_double/)
    hVal(9:12) = (/2.0_c_double, 0.0_c_double, 1.0_c_double, 2.0_c_double/)
    hB(1:4) = (/2.0_c_double, 3.0_c_double, 3.0_c_double, 3.0_c_double/)
    hB(5:8) = 2 * hB(1:4)
    alpha = 1.0_c_double
    call hipCheck(hipMalloc(dVal, int(12, c_size_t) * 8))
    call hipCheck(hipMalloc(dB, int(8, c_size_t) * 8))
    call hipCheck(hipMalloc(dX, int(8, c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(12, c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dB, c_loc(hB(1)), int(8, c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_dbsrsm_buffer_size(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, nnzb, descr, dVal, dRowPtr, dColInd, bdim, info, &
         c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_dbsrsm_analysis(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, nnzb, descr, dVal, dRowPtr, dColInd, bdim, info, &
         rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    call rocsparseCheck(rocsparse_dbsrsm_solve(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, nnzb, c_loc(alpha), descr, dVal, dRowPtr, dColInd, bdim, &
         info, dB, n, dX, n, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    pos = -2
    stat = rocsparse_bsrsm_zero_pivot(handle, info, c_loc(pos))
    if (stat /= rocsparse_status_success .or. pos /= -1) then
      write(*,*) "FAILED! rocsparse_dbsrsm_solve zero pivot: status ", stat, " position ", pos
      call exit(1)
    end if
    call hipCheck(hipMemcpy(c_loc(hX(1)), dX, int(8, c_size_t) * 8, hipMemcpyDeviceToHost))
    ! X = [1 2] column by column
    do i = 1, 4
      if (abs(hX(i) - (1.0_c_double)) > 1.0e-12_c_double) then
        write(*,*) "FAILED! rocsparse_dbsrsm_solve column 1: entry ", i, " = ", hX(i)
        call exit(1)
      end if
    end do
    do i = 1, 4
      if (abs(hX(4+i) - (2 * 1.0_c_double)) > 1.0e-12_c_double) then
        write(*,*) "FAILED! rocsparse_dbsrsm_solve column 2: entry ", i, " = ", hX(4+i)
        call exit(1)
      end if
    end do
    call rocsparseCheck(rocsparse_bsrsm_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dBuf))
  end subroutine test_d

  subroutine test_c()
    complex(c_float_complex), target :: hVal(12), hB(8), hX(8), alpha
    type(c_ptr) :: dVal, dB, dX, dBuf, info
    integer(c_size_t), target :: bufSize
    integer(c_int), target :: pos
    integer(c_int) :: stat, i

    hVal(1:4) = (/cmplx(2, 0, c_float), cmplx(0, 0, c_float), cmplx(0, 1, c_float), cmplx(2, 0, c_float)/)
    hVal(5:8) = (/cmplx(0, 0, c_float), cmplx(0, 1, c_float), cmplx(0, 0, c_float), cmplx(0, 0, c_float)/)
    hVal(9:12) = (/cmplx(2, 0, c_float), cmplx(0, 0, c_float), cmplx(0, 1, c_float), cmplx(2, 0, c_float)/)
    hB(1:4) = (/cmplx(2, 0, c_float), cmplx(2, 1, c_float), cmplx(2, 1, c_float), cmplx(2, 1, c_float)/)
    hB(5:8) = 2 * hB(1:4)
    alpha = cmplx(1, 0, c_float)
    call hipCheck(hipMalloc(dVal, int(12, c_size_t) * 8))
    call hipCheck(hipMalloc(dB, int(8, c_size_t) * 8))
    call hipCheck(hipMalloc(dX, int(8, c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(12, c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dB, c_loc(hB(1)), int(8, c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_cbsrsm_buffer_size(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, nnzb, descr, dVal, dRowPtr, dColInd, bdim, info, &
         c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_cbsrsm_analysis(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, nnzb, descr, dVal, dRowPtr, dColInd, bdim, info, &
         rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    call rocsparseCheck(rocsparse_cbsrsm_solve(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, nnzb, c_loc(alpha), descr, dVal, dRowPtr, dColInd, bdim, &
         info, dB, n, dX, n, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    pos = -2
    stat = rocsparse_bsrsm_zero_pivot(handle, info, c_loc(pos))
    if (stat /= rocsparse_status_success .or. pos /= -1) then
      write(*,*) "FAILED! rocsparse_cbsrsm_solve zero pivot: status ", stat, " position ", pos
      call exit(1)
    end if
    call hipCheck(hipMemcpy(c_loc(hX(1)), dX, int(8, c_size_t) * 8, hipMemcpyDeviceToHost))
    ! X = [1 2] column by column
    do i = 1, 4
      if (abs(hX(i) - (cmplx(1, 0, c_float))) > 1.0e-5_c_float) then
        write(*,*) "FAILED! rocsparse_cbsrsm_solve column 1: entry ", i, " = ", hX(i)
        call exit(1)
      end if
    end do
    do i = 1, 4
      if (abs(hX(4+i) - (2 * cmplx(1, 0, c_float))) > 1.0e-5_c_float) then
        write(*,*) "FAILED! rocsparse_cbsrsm_solve column 2: entry ", i, " = ", hX(4+i)
        call exit(1)
      end if
    end do
    call rocsparseCheck(rocsparse_bsrsm_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dBuf))
  end subroutine test_c

  subroutine test_z()
    complex(c_double_complex), target :: hVal(12), hB(8), hX(8), alpha
    type(c_ptr) :: dVal, dB, dX, dBuf, info
    integer(c_size_t), target :: bufSize
    integer(c_int), target :: pos
    integer(c_int) :: stat, i

    hVal(1:4) = (/cmplx(2, 0, c_double), cmplx(0, 0, c_double), cmplx(0, 1, c_double), cmplx(2, 0, c_double)/)
    hVal(5:8) = (/cmplx(0, 0, c_double), cmplx(0, 1, c_double), cmplx(0, 0, c_double), cmplx(0, 0, c_double)/)
    hVal(9:12) = (/cmplx(2, 0, c_double), cmplx(0, 0, c_double), cmplx(0, 1, c_double), cmplx(2, 0, c_double)/)
    hB(1:4) = (/cmplx(2, 0, c_double), cmplx(2, 1, c_double), cmplx(2, 1, c_double), cmplx(2, 1, c_double)/)
    hB(5:8) = 2 * hB(1:4)
    alpha = cmplx(1, 0, c_double)
    call hipCheck(hipMalloc(dVal, int(12, c_size_t) * 16))
    call hipCheck(hipMalloc(dB, int(8, c_size_t) * 16))
    call hipCheck(hipMalloc(dX, int(8, c_size_t) * 16))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(12, c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dB, c_loc(hB(1)), int(8, c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_zbsrsm_buffer_size(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, nnzb, descr, dVal, dRowPtr, dColInd, bdim, info, &
         c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_zbsrsm_analysis(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, nnzb, descr, dVal, dRowPtr, dColInd, bdim, info, &
         rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    call rocsparseCheck(rocsparse_zbsrsm_solve(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, nnzb, c_loc(alpha), descr, dVal, dRowPtr, dColInd, bdim, &
         info, dB, n, dX, n, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    pos = -2
    stat = rocsparse_bsrsm_zero_pivot(handle, info, c_loc(pos))
    if (stat /= rocsparse_status_success .or. pos /= -1) then
      write(*,*) "FAILED! rocsparse_zbsrsm_solve zero pivot: status ", stat, " position ", pos
      call exit(1)
    end if
    call hipCheck(hipMemcpy(c_loc(hX(1)), dX, int(8, c_size_t) * 16, hipMemcpyDeviceToHost))
    ! X = [1 2] column by column
    do i = 1, 4
      if (abs(hX(i) - (cmplx(1, 0, c_double))) > 1.0e-12_c_double) then
        write(*,*) "FAILED! rocsparse_zbsrsm_solve column 1: entry ", i, " = ", hX(i)
        call exit(1)
      end if
    end do
    do i = 1, 4
      if (abs(hX(4+i) - (2 * cmplx(1, 0, c_double))) > 1.0e-12_c_double) then
        write(*,*) "FAILED! rocsparse_zbsrsm_solve column 2: entry ", i, " = ", hX(4+i)
        call exit(1)
      end if
    end do
    call rocsparseCheck(rocsparse_bsrsm_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dBuf))
  end subroutine test_z

end program rocsparse_bsrsm_variants
