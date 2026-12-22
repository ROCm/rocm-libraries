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
! rocSPARSE bsrxmv, and bsrmv with its analysis step, in every precision (Fortran 2003)
!
! A is 4x4 in BSR with 2x2 row-major blocks, 2 block rows, 3 nonzero blocks
! (times 1+i in the complex precisions):
!
!   A = [ 1 2 0 1 ]    x = (1, 1, 1, 1),   A*x = (4, 8, 2, 2)
!       [ 3 4 1 0 ]
!       [ 0 0 2 0 ]    alpha = 2, beta = 1, y0 = 1
!       [ 0 0 0 2 ]
!
! For s, d, c and z:
!   - bsrxmv with the mask holding block row 1 only and the start/end pointer
!     arrays (0, 2) and (2, 3): y = (1, 1, 2*2+1, 2*2+1), block row 0 untouched,
!   - bsrmv_analysis on a mat info object, bsrmv with that info: y = 2*A*x + 1,
!     then bsrmv_clear.
!!!!!!!!!!!!!!

program rocsparse_bsrxmv_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: mb = 2, nnzb = 3, bdim = 2, n = 4
  integer(c_int), target :: hRowPtr(3) = (/0, 2, 3/)
  integer(c_int), target :: hColInd(3) = (/0, 1, 1/)
  integer(c_int), target :: hMask(1) = (/1/)
  integer(c_int), target :: hStart(2) = (/0, 2/)
  integer(c_int), target :: hEnd(2) = (/2, 3/)
  real(c_double), parameter :: rVal(12) = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 0.0d0, 1.0d0, 1.0d0, 0.0d0, &
                                            2.0d0, 0.0d0, 0.0d0, 2.0d0/)
  real(c_double), parameter :: rAx(4) = (/4.0d0, 8.0d0, 2.0d0, 2.0d0/)
  type(c_ptr) :: dRowPtr = c_null_ptr, dColInd = c_null_ptr, dMask = c_null_ptr
  type(c_ptr) :: dStart = c_null_ptr, dEnd = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_bsrxmv_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(descr))

  call hipCheck(hipMalloc(dRowPtr, int(mb+1,c_size_t) * 4))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(mb+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dColInd, int(nnzb,c_size_t) * 4))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnzb,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dMask, int(1,c_size_t) * 4))
  call hipCheck(hipMemcpy(dMask, c_loc(hMask(1)), int(1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dStart, int(mb,c_size_t) * 4))
  call hipCheck(hipMemcpy(dStart, c_loc(hStart(1)), int(mb,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dEnd, int(mb,c_size_t) * 4))
  call hipCheck(hipMemcpy(dEnd, c_loc(hEnd(1)), int(mb,c_size_t) * 4, hipMemcpyHostToDevice))

  call run_s()
  call run_d()
  call run_c()
  call run_z()

  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dColInd))
  call hipCheck(hipFree(dMask))
  call hipCheck(hipFree(dStart))
  call hipCheck(hipFree(dEnd))
  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  write(*,*) "PASSED!"

contains

  subroutine run_s()
    real(c_float), target :: hVal(nnzb*bdim*bdim), hX(n), hY0(n), hY(n), hExp(n), alpha, beta
    type(c_ptr) :: info, dVal, dX, dY

    hVal = real(rVal, kind=c_float)
    hX = real(1.0d0, kind=c_float)
    hY0 = real(1.0d0, kind=c_float)
    alpha = real(2.0d0, kind=c_float)
    beta = real(1.0d0, kind=c_float)
    call hipCheck(hipMalloc(dVal, int(nnzb*bdim*bdim,c_size_t) * 4))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnzb*bdim*bdim,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dX, int(n,c_size_t) * 4))
    call hipCheck(hipMemcpy(dX, c_loc(hX(1)), int(n,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dY, int(n,c_size_t) * 4))

    ! bsrxmv: only block row 1 (rows 3 and 4) is updated.
    hExp(1:2) = hY0(1:2)
    hExp(3:4) = alpha * real(rAx(3:4), kind=c_float) + beta * hY0(3:4)
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(n,c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_sbsrxmv(handle, rocsparse_direction_row, rocsparse_operation_none, 1_c_int, &
         mb, mb, nnzb, c_loc(alpha), descr, dVal, dMask, dStart, dEnd, dColInd, bdim, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(n,c_size_t) * 4, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_sbsrxmv: ", hY, " expected ", hExp
      call exit(1)
    end if

    ! bsrmv after bsrmv_analysis
    hExp = alpha * real(rAx, kind=c_float) + beta * hY0
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_sbsrmv_analysis(handle, rocsparse_direction_row, rocsparse_operation_none, &
         mb, mb, nnzb, descr, dVal, dRowPtr, dColInd, bdim, info))
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(n,c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_sbsrmv(handle, rocsparse_direction_row, rocsparse_operation_none, &
         mb, mb, nnzb, c_loc(alpha), descr, dVal, dRowPtr, dColInd, bdim, info, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(n,c_size_t) * 4, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_sbsrmv: ", hY, " expected ", hExp
      call exit(1)
    end if
    call rocsparseCheck(rocsparse_bsrmv_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
  end subroutine run_s

  subroutine run_d()
    real(c_double), target :: hVal(nnzb*bdim*bdim), hX(n), hY0(n), hY(n), hExp(n), alpha, beta
    type(c_ptr) :: info, dVal, dX, dY

    hVal = real(rVal, kind=c_double)
    hX = real(1.0d0, kind=c_double)
    hY0 = real(1.0d0, kind=c_double)
    alpha = real(2.0d0, kind=c_double)
    beta = real(1.0d0, kind=c_double)
    call hipCheck(hipMalloc(dVal, int(nnzb*bdim*bdim,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnzb*bdim*bdim,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dX, int(n,c_size_t) * 8))
    call hipCheck(hipMemcpy(dX, c_loc(hX(1)), int(n,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dY, int(n,c_size_t) * 8))

    ! bsrxmv: only block row 1 (rows 3 and 4) is updated.
    hExp(1:2) = hY0(1:2)
    hExp(3:4) = alpha * real(rAx(3:4), kind=c_double) + beta * hY0(3:4)
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(n,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dbsrxmv(handle, rocsparse_direction_row, rocsparse_operation_none, 1_c_int, &
         mb, mb, nnzb, c_loc(alpha), descr, dVal, dMask, dStart, dEnd, dColInd, bdim, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(n,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_dbsrxmv: ", hY, " expected ", hExp
      call exit(1)
    end if

    ! bsrmv after bsrmv_analysis
    hExp = alpha * real(rAx, kind=c_double) + beta * hY0
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_dbsrmv_analysis(handle, rocsparse_direction_row, rocsparse_operation_none, &
         mb, mb, nnzb, descr, dVal, dRowPtr, dColInd, bdim, info))
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(n,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dbsrmv(handle, rocsparse_direction_row, rocsparse_operation_none, &
         mb, mb, nnzb, c_loc(alpha), descr, dVal, dRowPtr, dColInd, bdim, info, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(n,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_dbsrmv: ", hY, " expected ", hExp
      call exit(1)
    end if
    call rocsparseCheck(rocsparse_bsrmv_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
  end subroutine run_d

  subroutine run_c()
    complex(c_float_complex), target :: hVal(nnzb*bdim*bdim), hX(n), hY0(n), hY(n), hExp(n), alpha, beta
    type(c_ptr) :: info, dVal, dX, dY

    hVal = cmplx(rVal, rVal, kind=c_float)
    hX = cmplx(1.0d0, 0.0d0, kind=c_float)
    hY0 = cmplx(1.0d0, 0.0d0, kind=c_float)
    alpha = cmplx(2.0d0, 0.0d0, kind=c_float)
    beta = cmplx(1.0d0, 0.0d0, kind=c_float)
    call hipCheck(hipMalloc(dVal, int(nnzb*bdim*bdim,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnzb*bdim*bdim,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dX, int(n,c_size_t) * 8))
    call hipCheck(hipMemcpy(dX, c_loc(hX(1)), int(n,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dY, int(n,c_size_t) * 8))

    ! bsrxmv: only block row 1 (rows 3 and 4) is updated.
    hExp(1:2) = hY0(1:2)
    hExp(3:4) = alpha * cmplx(rAx(3:4), rAx(3:4), kind=c_float) + beta * hY0(3:4)
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(n,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_cbsrxmv(handle, rocsparse_direction_row, rocsparse_operation_none, 1_c_int, &
         mb, mb, nnzb, c_loc(alpha), descr, dVal, dMask, dStart, dEnd, dColInd, bdim, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(n,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_cbsrxmv: ", hY, " expected ", hExp
      call exit(1)
    end if

    ! bsrmv after bsrmv_analysis
    hExp = alpha * cmplx(rAx, rAx, kind=c_float) + beta * hY0
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_cbsrmv_analysis(handle, rocsparse_direction_row, rocsparse_operation_none, &
         mb, mb, nnzb, descr, dVal, dRowPtr, dColInd, bdim, info))
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(n,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_cbsrmv(handle, rocsparse_direction_row, rocsparse_operation_none, &
         mb, mb, nnzb, c_loc(alpha), descr, dVal, dRowPtr, dColInd, bdim, info, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(n,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_cbsrmv: ", hY, " expected ", hExp
      call exit(1)
    end if
    call rocsparseCheck(rocsparse_bsrmv_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
  end subroutine run_c

  subroutine run_z()
    complex(c_double_complex), target :: hVal(nnzb*bdim*bdim), hX(n), hY0(n), hY(n), hExp(n), alpha, beta
    type(c_ptr) :: info, dVal, dX, dY

    hVal = cmplx(rVal, rVal, kind=c_double)
    hX = cmplx(1.0d0, 0.0d0, kind=c_double)
    hY0 = cmplx(1.0d0, 0.0d0, kind=c_double)
    alpha = cmplx(2.0d0, 0.0d0, kind=c_double)
    beta = cmplx(1.0d0, 0.0d0, kind=c_double)
    call hipCheck(hipMalloc(dVal, int(nnzb*bdim*bdim,c_size_t) * 16))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnzb*bdim*bdim,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dX, int(n,c_size_t) * 16))
    call hipCheck(hipMemcpy(dX, c_loc(hX(1)), int(n,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dY, int(n,c_size_t) * 16))

    ! bsrxmv: only block row 1 (rows 3 and 4) is updated.
    hExp(1:2) = hY0(1:2)
    hExp(3:4) = alpha * cmplx(rAx(3:4), rAx(3:4), kind=c_double) + beta * hY0(3:4)
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(n,c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zbsrxmv(handle, rocsparse_direction_row, rocsparse_operation_none, 1_c_int, &
         mb, mb, nnzb, c_loc(alpha), descr, dVal, dMask, dStart, dEnd, dColInd, bdim, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(n,c_size_t) * 16, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_zbsrxmv: ", hY, " expected ", hExp
      call exit(1)
    end if

    ! bsrmv after bsrmv_analysis
    hExp = alpha * cmplx(rAx, rAx, kind=c_double) + beta * hY0
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_zbsrmv_analysis(handle, rocsparse_direction_row, rocsparse_operation_none, &
         mb, mb, nnzb, descr, dVal, dRowPtr, dColInd, bdim, info))
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(n,c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zbsrmv(handle, rocsparse_direction_row, rocsparse_operation_none, &
         mb, mb, nnzb, c_loc(alpha), descr, dVal, dRowPtr, dColInd, bdim, info, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(n,c_size_t) * 16, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_zbsrmv: ", hY, " expected ", hExp
      call exit(1)
    end if
    call rocsparseCheck(rocsparse_bsrmv_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
  end subroutine run_z

end program rocsparse_bsrxmv_variants
