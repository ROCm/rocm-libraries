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
! rocSPARSE csrmm, bsrmm, gebsrmm and gemmi in every precision (Fortran 2003)
!
! All products use alpha = 2, beta = 1 and C0 = 1 (column-major dense
! matrices), so C = 2*A*B + 1, and the sparse or dense matrix A is multiplied by
! 1+i in the complex precisions.
!   - csrmm: A is the 3x3 tridiagonal [4 1 0; 1 4 1; 0 1 4] in CSR,
!     B = [1 1; 2 0; 3 1], A*B = [6 4; 12 2; 14 4].
!   - bsrmm and gebsrmm (2x2 row-major blocks):
!       A = [1 2 0 1; 3 4 1 0; 0 0 2 0; 0 0 0 2],
!       B = [1 1; 1 0; 1 0; 1 1], A*B = [4 2; 8 3; 2 0; 2 2].
!   - gemmi (dense times sparse, B used transposed as the library requires):
!     A = [1 3 5; 2 4 6], B = [1 0 4; 0 2 0; 0 0 3] in CSR (not symmetric, so
!     B**T /= B), A*B**T = [21 6 15; 26 8 18]. In the complex precisions B is
!     multiplied by 1-i, so A*B**T = (1+i)*(1-i)*[...] = 2*[...] while A*B**H
!     would be (1+i)*(1+i)*[...] = 2i*[...]: a conjugation slip is caught.
! C is checked on the host after every call.
!!!!!!!!!!!!!!

program rocsparse_mm_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 3, nnz = 7, nrhs = 2
  integer(c_int), parameter :: mb = 2, nnzb = 3, bdim = 2, mbsr = 4
  integer(c_int), parameter :: gm = 2, gn = 3, gk = 3, gnnz = 4
  integer(c_int), target :: hRowPtr(4) = (/0, 2, 5, 7/)
  integer(c_int), target :: hColInd(7) = (/0, 1, 0, 1, 2, 1, 2/)
  integer(c_int), target :: hBsrRowPtr(3) = (/0, 2, 3/)
  integer(c_int), target :: hBsrColInd(3) = (/0, 1, 1/)
  integer(c_int), target :: hSpBRowPtr(4) = (/0, 2, 3, 4/)
  integer(c_int), target :: hSpBColInd(4) = (/0, 2, 1, 2/)
  real(c_double), parameter :: rVal(7) = (/4.0d0, 1.0d0, 1.0d0, 4.0d0, 1.0d0, 1.0d0, 4.0d0/)
  real(c_double), parameter :: rB(6) = (/1.0d0, 2.0d0, 3.0d0, 1.0d0, 0.0d0, 1.0d0/)
  real(c_double), parameter :: rAB(6) = (/6.0d0, 12.0d0, 14.0d0, 4.0d0, 2.0d0, 4.0d0/)
  real(c_double), parameter :: rBsrVal(12) = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 0.0d0, 1.0d0, 1.0d0, 0.0d0, &
                                               2.0d0, 0.0d0, 0.0d0, 2.0d0/)
  real(c_double), parameter :: rBsrB(8) = (/1.0d0, 1.0d0, 1.0d0, 1.0d0, 1.0d0, 0.0d0, 0.0d0, 1.0d0/)
  real(c_double), parameter :: rBsrAB(8) = (/4.0d0, 8.0d0, 2.0d0, 2.0d0, 2.0d0, 3.0d0, 0.0d0, 2.0d0/)
  real(c_double), parameter :: rDense(6) = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0, 6.0d0/)
  real(c_double), parameter :: rSpB(4) = (/1.0d0, 4.0d0, 2.0d0, 3.0d0/)
  real(c_double), parameter :: rDenseB(6) = (/21.0d0, 26.0d0, 6.0d0, 8.0d0, 15.0d0, 18.0d0/)
  type(c_ptr) :: dRowPtr = c_null_ptr, dColInd = c_null_ptr, dBsrRowPtr = c_null_ptr, dBsrColInd = c_null_ptr
  type(c_ptr) :: dSpBRowPtr = c_null_ptr, dSpBColInd = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_mm_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(descr))

  call hipCheck(hipMalloc(dRowPtr, int(m+1,c_size_t) * 4))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(m+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dColInd, int(nnz,c_size_t) * 4))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dBsrRowPtr, int(mb+1,c_size_t) * 4))
  call hipCheck(hipMemcpy(dBsrRowPtr, c_loc(hBsrRowPtr(1)), int(mb+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dBsrColInd, int(nnzb,c_size_t) * 4))
  call hipCheck(hipMemcpy(dBsrColInd, c_loc(hBsrColInd(1)), int(nnzb,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dSpBRowPtr, int(gn+1,c_size_t) * 4))
  call hipCheck(hipMemcpy(dSpBRowPtr, c_loc(hSpBRowPtr(1)), int(gn+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dSpBColInd, int(gnnz,c_size_t) * 4))
  call hipCheck(hipMemcpy(dSpBColInd, c_loc(hSpBColInd(1)), int(gnnz,c_size_t) * 4, hipMemcpyHostToDevice))

  call run_s()
  call run_d()
  call run_c()
  call run_z()

  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dColInd))
  call hipCheck(hipFree(dBsrRowPtr))
  call hipCheck(hipFree(dBsrColInd))
  call hipCheck(hipFree(dSpBRowPtr))
  call hipCheck(hipFree(dSpBColInd))
  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  write(*,*) "PASSED!"

contains

  subroutine run_s()
    real(c_float), target :: hVal(nnz), hB(m*nrhs), hC0(mbsr*nrhs), hC(mbsr*nrhs), hExp(mbsr*nrhs), alpha, beta
    real(c_float), target :: hBsrVal(nnzb*bdim*bdim), hBsrB(mbsr*nrhs), hDense(gm*gk), hSpB(gnnz)
    type(c_ptr) :: dVal, dB, dBsrVal, dBsrB, dDense, dSpB, dC

    hVal = real(rVal, kind=c_float)
    hB = real(rB, kind=c_float)
    hBsrVal = real(rBsrVal, kind=c_float)
    hBsrB = real(rBsrB, kind=c_float)
    hDense = real(rDense, kind=c_float)
    hSpB = real(rSpB, kind=c_float)
    hC0 = real(1.0d0, kind=c_float)
    alpha = real(2.0d0, kind=c_float)
    beta = real(1.0d0, kind=c_float)
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 4))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dB, int(m*nrhs,c_size_t) * 4))
    call hipCheck(hipMemcpy(dB, c_loc(hB(1)), int(m*nrhs,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dBsrVal, int(nnzb*bdim*bdim,c_size_t) * 4))
    call hipCheck(hipMemcpy(dBsrVal, c_loc(hBsrVal(1)), int(nnzb*bdim*bdim,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dBsrB, int(mbsr*nrhs,c_size_t) * 4))
    call hipCheck(hipMemcpy(dBsrB, c_loc(hBsrB(1)), int(mbsr*nrhs,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dDense, int(gm*gk,c_size_t) * 4))
    call hipCheck(hipMemcpy(dDense, c_loc(hDense(1)), int(gm*gk,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dSpB, int(gnnz,c_size_t) * 4))
    call hipCheck(hipMemcpy(dSpB, c_loc(hSpB(1)), int(gnnz,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dC, int(mbsr*nrhs,c_size_t) * 4))

    ! csrmm: C (3x2) = alpha*A*B + beta*C0
    hExp(1:m*nrhs) = alpha * real(rAB, kind=c_float) + beta * hC0(1:m*nrhs)
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(m*nrhs,c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_scsrmm(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, nrhs, m, nnz, c_loc(alpha), descr, dVal, dRowPtr, dColInd, dB, m, c_loc(beta), dC, m))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(m*nrhs,c_size_t) * 4, hipMemcpyDeviceToHost))
    if (any(abs(hC(1:m*nrhs) - hExp(1:m*nrhs)) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_scsrmm: ", hC(1:m*nrhs), " expected ", hExp(1:m*nrhs)
      call exit(1)
    end if

    ! bsrmm: C (4x2) = alpha*A*B + beta*C0
    hExp = alpha * real(rBsrAB, kind=c_float) + beta * hC0
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(mbsr*nrhs,c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_sbsrmm(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, mb, nnzb, c_loc(alpha), descr, dBsrVal, dBsrRowPtr, dBsrColInd, &
         bdim, dBsrB, mbsr, c_loc(beta), dC, mbsr))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(mbsr*nrhs,c_size_t) * 4, hipMemcpyDeviceToHost))
    if (any(abs(hC - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_sbsrmm: ", hC, " expected ", hExp
      call exit(1)
    end if

    ! gebsrmm: the same matrix as a general BSR with 2x2 blocks
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(mbsr*nrhs,c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_sgebsrmm(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, mb, nnzb, c_loc(alpha), descr, dBsrVal, dBsrRowPtr, dBsrColInd, &
         bdim, bdim, dBsrB, mbsr, c_loc(beta), dC, mbsr))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(mbsr*nrhs,c_size_t) * 4, hipMemcpyDeviceToHost))
    if (any(abs(hC - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_sgebsrmm: ", hC, " expected ", hExp
      call exit(1)
    end if

    ! gemmi: C (2x3) = alpha*A*op(B) + beta*C0 with op(B) = B**T, B = [1 0 4; 0 2 0; 0 0 3]
    hExp(1:gm*gn) = alpha * real(rDenseB, kind=c_float) + beta * hC0(1:gm*gn)
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(gm*gn,c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_sgemmi(handle, rocsparse_operation_none, rocsparse_operation_transpose, &
         gm, gn, gk, gnnz, c_loc(alpha), dDense, gm, descr, dSpB, dSpBRowPtr, dSpBColInd, c_loc(beta), dC, gm))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(gm*gn,c_size_t) * 4, hipMemcpyDeviceToHost))
    if (any(abs(hC(1:gm*gn) - hExp(1:gm*gn)) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_sgemmi: ", hC(1:gm*gn), " expected ", hExp(1:gm*gn)
      call exit(1)
    end if

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dBsrVal))
    call hipCheck(hipFree(dBsrB))
    call hipCheck(hipFree(dDense))
    call hipCheck(hipFree(dSpB))
    call hipCheck(hipFree(dC))
  end subroutine run_s

  subroutine run_d()
    real(c_double), target :: hVal(nnz), hB(m*nrhs), hC0(mbsr*nrhs), hC(mbsr*nrhs), hExp(mbsr*nrhs), alpha, beta
    real(c_double), target :: hBsrVal(nnzb*bdim*bdim), hBsrB(mbsr*nrhs), hDense(gm*gk), hSpB(gnnz)
    type(c_ptr) :: dVal, dB, dBsrVal, dBsrB, dDense, dSpB, dC

    hVal = real(rVal, kind=c_double)
    hB = real(rB, kind=c_double)
    hBsrVal = real(rBsrVal, kind=c_double)
    hBsrB = real(rBsrB, kind=c_double)
    hDense = real(rDense, kind=c_double)
    hSpB = real(rSpB, kind=c_double)
    hC0 = real(1.0d0, kind=c_double)
    alpha = real(2.0d0, kind=c_double)
    beta = real(1.0d0, kind=c_double)
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dB, int(m*nrhs,c_size_t) * 8))
    call hipCheck(hipMemcpy(dB, c_loc(hB(1)), int(m*nrhs,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dBsrVal, int(nnzb*bdim*bdim,c_size_t) * 8))
    call hipCheck(hipMemcpy(dBsrVal, c_loc(hBsrVal(1)), int(nnzb*bdim*bdim,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dBsrB, int(mbsr*nrhs,c_size_t) * 8))
    call hipCheck(hipMemcpy(dBsrB, c_loc(hBsrB(1)), int(mbsr*nrhs,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dDense, int(gm*gk,c_size_t) * 8))
    call hipCheck(hipMemcpy(dDense, c_loc(hDense(1)), int(gm*gk,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dSpB, int(gnnz,c_size_t) * 8))
    call hipCheck(hipMemcpy(dSpB, c_loc(hSpB(1)), int(gnnz,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dC, int(mbsr*nrhs,c_size_t) * 8))

    ! csrmm: C (3x2) = alpha*A*B + beta*C0
    hExp(1:m*nrhs) = alpha * real(rAB, kind=c_double) + beta * hC0(1:m*nrhs)
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(m*nrhs,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dcsrmm(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, nrhs, m, nnz, c_loc(alpha), descr, dVal, dRowPtr, dColInd, dB, m, c_loc(beta), dC, m))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(m*nrhs,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hC(1:m*nrhs) - hExp(1:m*nrhs)) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_dcsrmm: ", hC(1:m*nrhs), " expected ", hExp(1:m*nrhs)
      call exit(1)
    end if

    ! bsrmm: C (4x2) = alpha*A*B + beta*C0
    hExp = alpha * real(rBsrAB, kind=c_double) + beta * hC0
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(mbsr*nrhs,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dbsrmm(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, mb, nnzb, c_loc(alpha), descr, dBsrVal, dBsrRowPtr, dBsrColInd, &
         bdim, dBsrB, mbsr, c_loc(beta), dC, mbsr))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(mbsr*nrhs,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hC - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_dbsrmm: ", hC, " expected ", hExp
      call exit(1)
    end if

    ! gebsrmm: the same matrix as a general BSR with 2x2 blocks
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(mbsr*nrhs,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dgebsrmm(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, mb, nnzb, c_loc(alpha), descr, dBsrVal, dBsrRowPtr, dBsrColInd, &
         bdim, bdim, dBsrB, mbsr, c_loc(beta), dC, mbsr))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(mbsr*nrhs,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hC - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_dgebsrmm: ", hC, " expected ", hExp
      call exit(1)
    end if

    ! gemmi: C (2x3) = alpha*A*op(B) + beta*C0 with op(B) = B**T, B = [1 0 4; 0 2 0; 0 0 3]
    hExp(1:gm*gn) = alpha * real(rDenseB, kind=c_double) + beta * hC0(1:gm*gn)
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(gm*gn,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_dgemmi(handle, rocsparse_operation_none, rocsparse_operation_transpose, &
         gm, gn, gk, gnnz, c_loc(alpha), dDense, gm, descr, dSpB, dSpBRowPtr, dSpBColInd, c_loc(beta), dC, gm))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(gm*gn,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hC(1:gm*gn) - hExp(1:gm*gn)) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_dgemmi: ", hC(1:gm*gn), " expected ", hExp(1:gm*gn)
      call exit(1)
    end if

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dBsrVal))
    call hipCheck(hipFree(dBsrB))
    call hipCheck(hipFree(dDense))
    call hipCheck(hipFree(dSpB))
    call hipCheck(hipFree(dC))
  end subroutine run_d

  subroutine run_c()
    complex(c_float_complex), target :: hVal(nnz), hB(m*nrhs), hC0(mbsr*nrhs), hC(mbsr*nrhs), hExp(mbsr*nrhs), alpha, beta
    complex(c_float_complex), target :: hBsrVal(nnzb*bdim*bdim), hBsrB(mbsr*nrhs), hDense(gm*gk), hSpB(gnnz)
    type(c_ptr) :: dVal, dB, dBsrVal, dBsrB, dDense, dSpB, dC

    hVal = cmplx(rVal, rVal, kind=c_float)
    hB = cmplx(rB, 0.0d0, kind=c_float)
    hBsrVal = cmplx(rBsrVal, rBsrVal, kind=c_float)
    hBsrB = cmplx(rBsrB, 0.0d0, kind=c_float)
    hDense = cmplx(rDense, rDense, kind=c_float)
    hSpB = cmplx(rSpB, -rSpB, kind=c_float)
    hC0 = cmplx(1.0d0, 0.0d0, kind=c_float)
    alpha = cmplx(2.0d0, 0.0d0, kind=c_float)
    beta = cmplx(1.0d0, 0.0d0, kind=c_float)
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dB, int(m*nrhs,c_size_t) * 8))
    call hipCheck(hipMemcpy(dB, c_loc(hB(1)), int(m*nrhs,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dBsrVal, int(nnzb*bdim*bdim,c_size_t) * 8))
    call hipCheck(hipMemcpy(dBsrVal, c_loc(hBsrVal(1)), int(nnzb*bdim*bdim,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dBsrB, int(mbsr*nrhs,c_size_t) * 8))
    call hipCheck(hipMemcpy(dBsrB, c_loc(hBsrB(1)), int(mbsr*nrhs,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dDense, int(gm*gk,c_size_t) * 8))
    call hipCheck(hipMemcpy(dDense, c_loc(hDense(1)), int(gm*gk,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dSpB, int(gnnz,c_size_t) * 8))
    call hipCheck(hipMemcpy(dSpB, c_loc(hSpB(1)), int(gnnz,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dC, int(mbsr*nrhs,c_size_t) * 8))

    ! csrmm: C (3x2) = alpha*A*B + beta*C0
    hExp(1:m*nrhs) = alpha * cmplx(rAB, rAB, kind=c_float) + beta * hC0(1:m*nrhs)
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(m*nrhs,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_ccsrmm(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, nrhs, m, nnz, c_loc(alpha), descr, dVal, dRowPtr, dColInd, dB, m, c_loc(beta), dC, m))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(m*nrhs,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hC(1:m*nrhs) - hExp(1:m*nrhs)) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_ccsrmm: ", hC(1:m*nrhs), " expected ", hExp(1:m*nrhs)
      call exit(1)
    end if

    ! bsrmm: C (4x2) = alpha*A*B + beta*C0
    hExp = alpha * cmplx(rBsrAB, rBsrAB, kind=c_float) + beta * hC0
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(mbsr*nrhs,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_cbsrmm(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, mb, nnzb, c_loc(alpha), descr, dBsrVal, dBsrRowPtr, dBsrColInd, &
         bdim, dBsrB, mbsr, c_loc(beta), dC, mbsr))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(mbsr*nrhs,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hC - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_cbsrmm: ", hC, " expected ", hExp
      call exit(1)
    end if

    ! gebsrmm: the same matrix as a general BSR with 2x2 blocks
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(mbsr*nrhs,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_cgebsrmm(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, mb, nnzb, c_loc(alpha), descr, dBsrVal, dBsrRowPtr, dBsrColInd, &
         bdim, bdim, dBsrB, mbsr, c_loc(beta), dC, mbsr))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(mbsr*nrhs,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hC - hExp) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_cgebsrmm: ", hC, " expected ", hExp
      call exit(1)
    end if

    ! gemmi: C (2x3) = alpha*A*op(B) + beta*C0 with op(B) = B**T, B = [1 0 4; 0 2 0; 0 0 3]
    hExp(1:gm*gn) = alpha * cmplx(2.0d0 * rDenseB, 0.0d0, kind=c_float) + beta * hC0(1:gm*gn)
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(gm*gn,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_cgemmi(handle, rocsparse_operation_none, rocsparse_operation_transpose, &
         gm, gn, gk, gnnz, c_loc(alpha), dDense, gm, descr, dSpB, dSpBRowPtr, dSpBColInd, c_loc(beta), dC, gm))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(gm*gn,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (any(abs(hC(1:gm*gn) - hExp(1:gm*gn)) > 1.0e-4)) then
      write(*,*) "FAILED! rocsparse_cgemmi: ", hC(1:gm*gn), " expected ", hExp(1:gm*gn)
      call exit(1)
    end if

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dBsrVal))
    call hipCheck(hipFree(dBsrB))
    call hipCheck(hipFree(dDense))
    call hipCheck(hipFree(dSpB))
    call hipCheck(hipFree(dC))
  end subroutine run_c

  subroutine run_z()
    complex(c_double_complex), target :: hVal(nnz), hB(m*nrhs), hC0(mbsr*nrhs), hC(mbsr*nrhs), hExp(mbsr*nrhs), alpha, beta
    complex(c_double_complex), target :: hBsrVal(nnzb*bdim*bdim), hBsrB(mbsr*nrhs), hDense(gm*gk), hSpB(gnnz)
    type(c_ptr) :: dVal, dB, dBsrVal, dBsrB, dDense, dSpB, dC

    hVal = cmplx(rVal, rVal, kind=c_double)
    hB = cmplx(rB, 0.0d0, kind=c_double)
    hBsrVal = cmplx(rBsrVal, rBsrVal, kind=c_double)
    hBsrB = cmplx(rBsrB, 0.0d0, kind=c_double)
    hDense = cmplx(rDense, rDense, kind=c_double)
    hSpB = cmplx(rSpB, -rSpB, kind=c_double)
    hC0 = cmplx(1.0d0, 0.0d0, kind=c_double)
    alpha = cmplx(2.0d0, 0.0d0, kind=c_double)
    beta = cmplx(1.0d0, 0.0d0, kind=c_double)
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 16))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dB, int(m*nrhs,c_size_t) * 16))
    call hipCheck(hipMemcpy(dB, c_loc(hB(1)), int(m*nrhs,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dBsrVal, int(nnzb*bdim*bdim,c_size_t) * 16))
    call hipCheck(hipMemcpy(dBsrVal, c_loc(hBsrVal(1)), int(nnzb*bdim*bdim,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dBsrB, int(mbsr*nrhs,c_size_t) * 16))
    call hipCheck(hipMemcpy(dBsrB, c_loc(hBsrB(1)), int(mbsr*nrhs,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dDense, int(gm*gk,c_size_t) * 16))
    call hipCheck(hipMemcpy(dDense, c_loc(hDense(1)), int(gm*gk,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dSpB, int(gnnz,c_size_t) * 16))
    call hipCheck(hipMemcpy(dSpB, c_loc(hSpB(1)), int(gnnz,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dC, int(mbsr*nrhs,c_size_t) * 16))

    ! csrmm: C (3x2) = alpha*A*B + beta*C0
    hExp(1:m*nrhs) = alpha * cmplx(rAB, rAB, kind=c_double) + beta * hC0(1:m*nrhs)
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(m*nrhs,c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zcsrmm(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, nrhs, m, nnz, c_loc(alpha), descr, dVal, dRowPtr, dColInd, dB, m, c_loc(beta), dC, m))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(m*nrhs,c_size_t) * 16, hipMemcpyDeviceToHost))
    if (any(abs(hC(1:m*nrhs) - hExp(1:m*nrhs)) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_zcsrmm: ", hC(1:m*nrhs), " expected ", hExp(1:m*nrhs)
      call exit(1)
    end if

    ! bsrmm: C (4x2) = alpha*A*B + beta*C0
    hExp = alpha * cmplx(rBsrAB, rBsrAB, kind=c_double) + beta * hC0
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(mbsr*nrhs,c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zbsrmm(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, mb, nnzb, c_loc(alpha), descr, dBsrVal, dBsrRowPtr, dBsrColInd, &
         bdim, dBsrB, mbsr, c_loc(beta), dC, mbsr))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(mbsr*nrhs,c_size_t) * 16, hipMemcpyDeviceToHost))
    if (any(abs(hC - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_zbsrmm: ", hC, " expected ", hExp
      call exit(1)
    end if

    ! gebsrmm: the same matrix as a general BSR with 2x2 blocks
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(mbsr*nrhs,c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zgebsrmm(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, nrhs, mb, nnzb, c_loc(alpha), descr, dBsrVal, dBsrRowPtr, dBsrColInd, &
         bdim, bdim, dBsrB, mbsr, c_loc(beta), dC, mbsr))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(mbsr*nrhs,c_size_t) * 16, hipMemcpyDeviceToHost))
    if (any(abs(hC - hExp) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_zgebsrmm: ", hC, " expected ", hExp
      call exit(1)
    end if

    ! gemmi: C (2x3) = alpha*A*op(B) + beta*C0 with op(B) = B**T, B = [1 0 4; 0 2 0; 0 0 3]
    hExp(1:gm*gn) = alpha * cmplx(2.0d0 * rDenseB, 0.0d0, kind=c_double) + beta * hC0(1:gm*gn)
    call hipCheck(hipMemcpy(dC, c_loc(hC0(1)), int(gm*gn,c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_zgemmi(handle, rocsparse_operation_none, rocsparse_operation_transpose, &
         gm, gn, gk, gnnz, c_loc(alpha), dDense, gm, descr, dSpB, dSpBRowPtr, dSpBColInd, c_loc(beta), dC, gm))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hC(1)), dC, int(gm*gn,c_size_t) * 16, hipMemcpyDeviceToHost))
    if (any(abs(hC(1:gm*gn) - hExp(1:gm*gn)) > 1.0d-10)) then
      write(*,*) "FAILED! rocsparse_zgemmi: ", hC(1:gm*gn), " expected ", hExp(1:gm*gn)
      call exit(1)
    end if

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dBsrVal))
    call hipCheck(hipFree(dBsrB))
    call hipCheck(hipFree(dDense))
    call hipCheck(hipFree(dSpB))
    call hipCheck(hipFree(dC))
  end subroutine run_z

end program rocsparse_mm_variants
