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
! rocSPARSE csrmv in every precision with the analysis step (Fortran 2003)
!
! For s, d, c and z: csrmv_analysis on a mat info object, csrmv with that info,
! then csrmv_clear. A is the 3x3 tridiagonal matrix below (times 1+i in the
! complex precisions), x = (1, 2, 3), y0 = 1, alpha = 2 and beta = 1, so
!
!   A = [ 4 1 0 ]    A*x = (6, 12, 14),   y = 2*A*x + 1.
!       [ 1 4 1 ]
!       [ 0 1 4 ]
!
! y is checked on the host for every precision.
!!!!!!!!!!!!!!

program rocsparse_csrmv_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 3, nnz = 7
  integer(c_int), target :: hRowPtr(4) = (/0, 2, 5, 7/)
  integer(c_int), target :: hColInd(7) = (/0, 1, 0, 1, 2, 1, 2/)
  real(c_double), parameter :: rVal(7) = (/4.0d0, 1.0d0, 1.0d0, 4.0d0, 1.0d0, 1.0d0, 4.0d0/)
  real(c_double), parameter :: rX(3) = (/1.0d0, 2.0d0, 3.0d0/)
  real(c_double), parameter :: rAx(3) = (/6.0d0, 12.0d0, 14.0d0/)
  type(c_ptr) :: dRowPtr = c_null_ptr, dColInd = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_csrmv_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(descr))

  call hipCheck(hipMalloc(dRowPtr, int(m+1,c_size_t) * 4))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(m+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dColInd, int(nnz,c_size_t) * 4))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))

  call run_s()
  call run_d()
  call run_c()
  call run_z()

  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dColInd))
  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  write(*,*) "PASSED!"

contains

  subroutine run_s()
    real(c_float), target :: hVal(nnz), hX(m), hY(m), hExp(m), alpha, beta
    type(c_ptr) :: info, dVal, dX, dY

    hVal = real(rVal, kind=c_float)
    hX = real(rX, kind=c_float)
    hY = real(1.0d0, kind=c_float)
    alpha = real(2.0d0, kind=c_float)
    beta = real(1.0d0, kind=c_float)
    hExp = alpha * real(rAx, kind=c_float) + beta
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 4))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dX, int(m,c_size_t) * 4))
    call hipCheck(hipMemcpy(dX, c_loc(hX(1)), int(m,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dY, int(m,c_size_t) * 4))
    call hipCheck(hipMemcpy(dY, c_loc(hY(1)), int(m,c_size_t) * 4, hipMemcpyHostToDevice))

    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_scsrmv_analysis(handle, rocsparse_operation_none, m, m, nnz, descr, &
         dVal, dRowPtr, dColInd, info))
    call rocsparseCheck(rocsparse_scsrmv(handle, rocsparse_operation_none, m, m, nnz, c_loc(alpha), descr, &
         dVal, dRowPtr, dColInd, info, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 4, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_scsrmv: ", hY, " expected ", hExp
      call exit(1)
    end if
    call rocsparseCheck(rocsparse_csrmv_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
  end subroutine run_s

  subroutine run_d()
    real(c_double), target :: hVal(nnz), hX(m), hY(m), hExp(m), alpha, beta
    type(c_ptr) :: info, dVal, dX, dY

    hVal = real(rVal, kind=c_double)
    hX = real(rX, kind=c_double)
    hY = real(1.0d0, kind=c_double)
    alpha = real(2.0d0, kind=c_double)
    beta = real(1.0d0, kind=c_double)
    hExp = alpha * real(rAx, kind=c_double) + beta
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dX, int(m,c_size_t) * 8))
    call hipCheck(hipMemcpy(dX, c_loc(hX(1)), int(m,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dY, int(m,c_size_t) * 8))
    call hipCheck(hipMemcpy(dY, c_loc(hY(1)), int(m,c_size_t) * 8, hipMemcpyHostToDevice))

    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_dcsrmv_analysis(handle, rocsparse_operation_none, m, m, nnz, descr, &
         dVal, dRowPtr, dColInd, info))
    call rocsparseCheck(rocsparse_dcsrmv(handle, rocsparse_operation_none, m, m, nnz, c_loc(alpha), descr, &
         dVal, dRowPtr, dColInd, info, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_dcsrmv: ", hY, " expected ", hExp
      call exit(1)
    end if
    call rocsparseCheck(rocsparse_csrmv_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
  end subroutine run_d

  subroutine run_c()
    complex(c_float_complex), target :: hVal(nnz), hX(m), hY(m), hExp(m), alpha, beta
    type(c_ptr) :: info, dVal, dX, dY

    hVal = cmplx(rVal, rVal, kind=c_float)
    hX = cmplx(rX, 0.0d0, kind=c_float)
    hY = cmplx(1.0d0, 0.0d0, kind=c_float)
    alpha = cmplx(2.0d0, 0.0d0, kind=c_float)
    beta = cmplx(1.0d0, 0.0d0, kind=c_float)
    hExp = alpha * cmplx(rAx, rAx, kind=c_float) + beta
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dX, int(m,c_size_t) * 8))
    call hipCheck(hipMemcpy(dX, c_loc(hX(1)), int(m,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dY, int(m,c_size_t) * 8))
    call hipCheck(hipMemcpy(dY, c_loc(hY(1)), int(m,c_size_t) * 8, hipMemcpyHostToDevice))

    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_ccsrmv_analysis(handle, rocsparse_operation_none, m, m, nnz, descr, &
         dVal, dRowPtr, dColInd, info))
    call rocsparseCheck(rocsparse_ccsrmv(handle, rocsparse_operation_none, m, m, nnz, c_loc(alpha), descr, &
         dVal, dRowPtr, dColInd, info, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_ccsrmv: ", hY, " expected ", hExp
      call exit(1)
    end if
    call rocsparseCheck(rocsparse_csrmv_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
  end subroutine run_c

  subroutine run_z()
    complex(c_double_complex), target :: hVal(nnz), hX(m), hY(m), hExp(m), alpha, beta
    type(c_ptr) :: info, dVal, dX, dY

    hVal = cmplx(rVal, rVal, kind=c_double)
    hX = cmplx(rX, 0.0d0, kind=c_double)
    hY = cmplx(1.0d0, 0.0d0, kind=c_double)
    alpha = cmplx(2.0d0, 0.0d0, kind=c_double)
    beta = cmplx(1.0d0, 0.0d0, kind=c_double)
    hExp = alpha * cmplx(rAx, rAx, kind=c_double) + beta
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 16))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dX, int(m,c_size_t) * 16))
    call hipCheck(hipMemcpy(dX, c_loc(hX(1)), int(m,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dY, int(m,c_size_t) * 16))
    call hipCheck(hipMemcpy(dY, c_loc(hY(1)), int(m,c_size_t) * 16, hipMemcpyHostToDevice))

    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_zcsrmv_analysis(handle, rocsparse_operation_none, m, m, nnz, descr, &
         dVal, dRowPtr, dColInd, info))
    call rocsparseCheck(rocsparse_zcsrmv(handle, rocsparse_operation_none, m, m, nnz, c_loc(alpha), descr, &
         dVal, dRowPtr, dColInd, info, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 16, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_zcsrmv: ", hY, " expected ", hExp
      call exit(1)
    end if
    call rocsparseCheck(rocsparse_csrmv_clear(handle, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
  end subroutine run_z

end program rocsparse_csrmv_variants
