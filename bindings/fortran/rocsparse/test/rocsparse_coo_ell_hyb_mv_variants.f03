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
! rocSPARSE coomv, ellmv and hybmv in every precision (Fortran 2003)
!
! The same 3x3 tridiagonal matrix (times 1+i in the complex precisions) is
! stored in COO, in ELL of width 3 (column-major slots, padding column -1) and
! in HYB (built from CSR by csr2hyb with the automatic partition). With
! x = (1, 2, 3), y0 = 1, alpha = 2 and beta = 1 each routine must give
!
!   A = [ 4 1 0 ]    A*x = (6, 12, 14),   y = 2*A*x + 1.
!       [ 1 4 1 ]
!       [ 0 1 4 ]
!
! y is reset before every call and checked on the host after it.
!!!!!!!!!!!!!!

program rocsparse_coo_ell_hyb_mv_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 3, nnz = 7, ell_width = 3
  integer(c_int), target :: hRowPtr(4) = (/0, 2, 5, 7/)
  integer(c_int), target :: hRowInd(7) = (/0, 0, 1, 1, 1, 2, 2/)
  integer(c_int), target :: hColInd(7) = (/0, 1, 0, 1, 2, 1, 2/)
  integer(c_int), target :: hEllCol(9) = (/0, 0, 1, 1, 1, 2, -1, 2, -1/)
  real(c_double), parameter :: rVal(7) = (/4.0d0, 1.0d0, 1.0d0, 4.0d0, 1.0d0, 1.0d0, 4.0d0/)
  real(c_double), parameter :: rEll(9) = (/4.0d0, 1.0d0, 1.0d0, 1.0d0, 4.0d0, 4.0d0, 0.0d0, 1.0d0, 0.0d0/)
  real(c_double), parameter :: rX(3) = (/1.0d0, 2.0d0, 3.0d0/)
  real(c_double), parameter :: rAx(3) = (/6.0d0, 12.0d0, 14.0d0/)
  type(c_ptr) :: dRowPtr = c_null_ptr, dRowInd = c_null_ptr, dColInd = c_null_ptr, dEllCol = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_coo_ell_hyb_mv_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(descr))

  call hipCheck(hipMalloc(dRowPtr, int(m+1,c_size_t) * 4))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(m+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dRowInd, int(nnz,c_size_t) * 4))
  call hipCheck(hipMemcpy(dRowInd, c_loc(hRowInd(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dColInd, int(nnz,c_size_t) * 4))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dEllCol, int(m*ell_width,c_size_t) * 4))
  call hipCheck(hipMemcpy(dEllCol, c_loc(hEllCol(1)), int(m*ell_width,c_size_t) * 4, hipMemcpyHostToDevice))

  call run_s()
  call run_d()
  call run_c()
  call run_z()

  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dRowInd))
  call hipCheck(hipFree(dColInd))
  call hipCheck(hipFree(dEllCol))
  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  write(*,*) "PASSED!"

contains

  subroutine run_s()
    real(c_float), target :: hVal(nnz), hEll(m*ell_width), hX(m), hY0(m), hY(m), hExp(m), alpha, beta
    type(c_ptr) :: hyb, dVal, dEll, dX, dY

    hVal = real(rVal, kind=c_float)
    hEll = real(rEll, kind=c_float)
    hX = real(rX, kind=c_float)
    hY0 = real(1.0d0, kind=c_float)
    alpha = real(2.0d0, kind=c_float)
    beta = real(1.0d0, kind=c_float)
    hExp = alpha * real(rAx, kind=c_float) + beta
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 4))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dEll, int(m*ell_width,c_size_t) * 4))
    call hipCheck(hipMemcpy(dEll, c_loc(hEll(1)), int(m*ell_width,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dX, int(m,c_size_t) * 4))
    call hipCheck(hipMemcpy(dX, c_loc(hX(1)), int(m,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dY, int(m,c_size_t) * 4))

    ! COO
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(m,c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_scoomv(handle, rocsparse_operation_none, m, m, nnz, c_loc(alpha), descr, &
         dVal, dRowInd, dColInd, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 4, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_scoomv: ", hY, " expected ", hExp
      call exit(1)
    end if

    ! ELL
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(m,c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_sellmv(handle, rocsparse_operation_none, m, m, c_loc(alpha), descr, &
         dEll, dEllCol, ell_width, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 4, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_sellmv: ", hY, " expected ", hExp
      call exit(1)
    end if

    ! HYB
    call rocsparseCheck(rocsparse_create_hyb_mat(hyb))
    call rocsparseCheck(rocsparse_scsr2hyb(handle, m, m, descr, dVal, dRowPtr, dColInd, hyb, 0_c_int, &
         rocsparse_hyb_partition_auto))
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(m,c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_shybmv(handle, rocsparse_operation_none, c_loc(alpha), descr, hyb, &
         dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 4, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_shybmv: ", hY, " expected ", hExp
      call exit(1)
    end if
    call rocsparseCheck(rocsparse_destroy_hyb_mat(hyb))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dEll))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
  end subroutine run_s

  subroutine run_d()
    real(c_double), target :: hVal(nnz), hEll(m*ell_width), hX(m), hY0(m), hY(m), hExp(m), alpha, beta
    type(c_ptr) :: hyb, dVal, dEll, dX, dY

    hVal = real(rVal, kind=c_double)
    hEll = real(rEll, kind=c_double)
    hX = real(rX, kind=c_double)
    hY0 = real(1.0d0, kind=c_double)
    alpha = real(2.0d0, kind=c_double)
    beta = real(1.0d0, kind=c_double)
    hExp = alpha * real(rAx, kind=c_double) + beta
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dEll, int(m*ell_width,c_size_t) * 8))
    call hipCheck(hipMemcpy(dEll, c_loc(hEll(1)), int(m*ell_width,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dX, int(m,c_size_t) * 8))
    call hipCheck(hipMemcpy(dX, c_loc(hX(1)), int(m,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dY, int(m,c_size_t) * 8))

    ! COO
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(m,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dcoomv(handle, rocsparse_operation_none, m, m, nnz, c_loc(alpha), descr, &
         dVal, dRowInd, dColInd, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_dcoomv: ", hY, " expected ", hExp
      call exit(1)
    end if

    ! ELL
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(m,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dellmv(handle, rocsparse_operation_none, m, m, c_loc(alpha), descr, &
         dEll, dEllCol, ell_width, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_dellmv: ", hY, " expected ", hExp
      call exit(1)
    end if

    ! HYB
    call rocsparseCheck(rocsparse_create_hyb_mat(hyb))
    call rocsparseCheck(rocsparse_dcsr2hyb(handle, m, m, descr, dVal, dRowPtr, dColInd, hyb, 0_c_int, &
         rocsparse_hyb_partition_auto))
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(m,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dhybmv(handle, rocsparse_operation_none, c_loc(alpha), descr, hyb, &
         dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_dhybmv: ", hY, " expected ", hExp
      call exit(1)
    end if
    call rocsparseCheck(rocsparse_destroy_hyb_mat(hyb))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dEll))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
  end subroutine run_d

  subroutine run_c()
    complex(c_float_complex), target :: hVal(nnz), hEll(m*ell_width), hX(m), hY0(m), hY(m), hExp(m), alpha, beta
    type(c_ptr) :: hyb, dVal, dEll, dX, dY

    hVal = cmplx(rVal, rVal, kind=c_float)
    hEll = cmplx(rEll, rEll, kind=c_float)
    hX = cmplx(rX, 0.0d0, kind=c_float)
    hY0 = cmplx(1.0d0, 0.0d0, kind=c_float)
    alpha = cmplx(2.0d0, 0.0d0, kind=c_float)
    beta = cmplx(1.0d0, 0.0d0, kind=c_float)
    hExp = alpha * cmplx(rAx, rAx, kind=c_float) + beta
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dEll, int(m*ell_width,c_size_t) * 8))
    call hipCheck(hipMemcpy(dEll, c_loc(hEll(1)), int(m*ell_width,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dX, int(m,c_size_t) * 8))
    call hipCheck(hipMemcpy(dX, c_loc(hX(1)), int(m,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dY, int(m,c_size_t) * 8))

    ! COO
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(m,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_ccoomv(handle, rocsparse_operation_none, m, m, nnz, c_loc(alpha), descr, &
         dVal, dRowInd, dColInd, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_ccoomv: ", hY, " expected ", hExp
      call exit(1)
    end if

    ! ELL
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(m,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_cellmv(handle, rocsparse_operation_none, m, m, c_loc(alpha), descr, &
         dEll, dEllCol, ell_width, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_cellmv: ", hY, " expected ", hExp
      call exit(1)
    end if

    ! HYB
    call rocsparseCheck(rocsparse_create_hyb_mat(hyb))
    call rocsparseCheck(rocsparse_ccsr2hyb(handle, m, m, descr, dVal, dRowPtr, dColInd, hyb, 0_c_int, &
         rocsparse_hyb_partition_auto))
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(m,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_chybmv(handle, rocsparse_operation_none, c_loc(alpha), descr, hyb, &
         dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_chybmv: ", hY, " expected ", hExp
      call exit(1)
    end if
    call rocsparseCheck(rocsparse_destroy_hyb_mat(hyb))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dEll))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
  end subroutine run_c

  subroutine run_z()
    complex(c_double_complex), target :: hVal(nnz), hEll(m*ell_width), hX(m), hY0(m), hY(m), hExp(m), alpha, beta
    type(c_ptr) :: hyb, dVal, dEll, dX, dY

    hVal = cmplx(rVal, rVal, kind=c_double)
    hEll = cmplx(rEll, rEll, kind=c_double)
    hX = cmplx(rX, 0.0d0, kind=c_double)
    hY0 = cmplx(1.0d0, 0.0d0, kind=c_double)
    alpha = cmplx(2.0d0, 0.0d0, kind=c_double)
    beta = cmplx(1.0d0, 0.0d0, kind=c_double)
    hExp = alpha * cmplx(rAx, rAx, kind=c_double) + beta
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 16))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dEll, int(m*ell_width,c_size_t) * 16))
    call hipCheck(hipMemcpy(dEll, c_loc(hEll(1)), int(m*ell_width,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dX, int(m,c_size_t) * 16))
    call hipCheck(hipMemcpy(dX, c_loc(hX(1)), int(m,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dY, int(m,c_size_t) * 16))

    ! COO
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(m,c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zcoomv(handle, rocsparse_operation_none, m, m, nnz, c_loc(alpha), descr, &
         dVal, dRowInd, dColInd, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 16, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_zcoomv: ", hY, " expected ", hExp
      call exit(1)
    end if

    ! ELL
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(m,c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zellmv(handle, rocsparse_operation_none, m, m, c_loc(alpha), descr, &
         dEll, dEllCol, ell_width, dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 16, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_zellmv: ", hY, " expected ", hExp
      call exit(1)
    end if

    ! HYB
    call rocsparseCheck(rocsparse_create_hyb_mat(hyb))
    call rocsparseCheck(rocsparse_zcsr2hyb(handle, m, m, descr, dVal, dRowPtr, dColInd, hyb, 0_c_int, &
         rocsparse_hyb_partition_auto))
    call hipCheck(hipMemcpy(dY, c_loc(hY0(1)), int(m,c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zhybmv(handle, rocsparse_operation_none, c_loc(alpha), descr, hyb, &
         dX, c_loc(beta), dY))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(m,c_size_t) * 16, hipMemcpyDeviceToHost))
    if (any(abs(hY - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_zhybmv: ", hY, " expected ", hExp
      call exit(1)
    end if
    call rocsparseCheck(rocsparse_destroy_hyb_mat(hyb))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dEll))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
  end subroutine run_z

end program rocsparse_coo_ell_hyb_mv_variants
