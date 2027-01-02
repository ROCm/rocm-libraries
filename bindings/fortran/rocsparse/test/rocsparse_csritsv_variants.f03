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
! rocSPARSE csritsv for every precision (Fortran 2003)
!
! Solves A * y = b with the iterative (Jacobi) triangular solver of s/d/c/z
! csritsv, once with solve and once with solve_ex, starting from y = 0.
! For a triangular matrix the iteration is exact after n steps, so it must
! stop before the 20 allowed iterations with y = (1,1,1,1).
!
!   A = [ 2 0 0 0 ]   with o = 1 for s/d and o = i for c/z, so that
!       [ o 2 0 0 ]   b = A * (1,1,1,1) is (2, 2+o, 2+o, 2+o) and every
!       [ 0 o 2 0 ]   intermediate value is exact in single precision.
!       [ 0 0 o 2 ]
! The default matrix descriptor (general, lower fill mode, non-unit
! diagonal) is used. zero_pivot must return rocsparse_status_success with
! position -1, then the analysis data is released with the clear routine.
!!!!!!!!!!!!!!

program rocsparse_csritsv_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  ! 4x4 lower bidiagonal matrix in CSR: diagonal entries then the subdiagonal
  integer(c_int), parameter :: n = 4, nnz = 7
  integer(c_int), target :: hRowPtr(5) = (/0, 1, 3, 5, 7/)
  integer(c_int), target :: hColInd(7) = (/0, 0, 1, 1, 2, 2, 3/)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr
  type(c_ptr) :: dRowPtr = c_null_ptr, dColInd = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_csritsv_variants' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(dRowPtr, int(n+1, c_size_t) * 4))
  call hipCheck(hipMalloc(dColInd, int(nnz, c_size_t) * 4))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(n+1, c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnz, c_size_t) * 4, hipMemcpyHostToDevice))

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
    real(c_float), target :: hVal(7), hB(4), hX(4), alpha
    type(c_ptr) :: dVal, dB, dX, dBuf, info
    integer(c_size_t), target :: bufSize
    integer(c_int), target :: pos
    integer(c_int) :: stat, i
    real(c_float), target :: tol, hist(64)
    integer(c_int), target :: nmaxiter
    real(c_float), target :: hZero(4)

    hVal = (/2.0_c_float, 1.0_c_float, 2.0_c_float, 1.0_c_float, &
         2.0_c_float, 1.0_c_float, 2.0_c_float/)
    hB = (/2.0_c_float, 3.0_c_float, 3.0_c_float, 3.0_c_float/)
    alpha = 1.0_c_float
    hZero = 0.0_c_float
    tol = 1.0e-5_c_float
    call hipCheck(hipMalloc(dVal, int(7, c_size_t) * 4))
    call hipCheck(hipMalloc(dB, int(4, c_size_t) * 4))
    call hipCheck(hipMalloc(dX, int(4, c_size_t) * 4))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(7, c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dB, c_loc(hB(1)), int(4, c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_scsritsv_buffer_size(handle, rocsparse_operation_none, n, nnz, descr, dVal, &
         dRowPtr, dColInd, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_scsritsv_analysis(handle, rocsparse_operation_none, n, nnz, descr, dVal, &
         dRowPtr, dColInd, info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))

    ! Jacobi iterations from y = 0: exact after n steps for a triangular matrix
    call hipCheck(hipMemcpy(dX, c_loc(hZero(1)), int(4, c_size_t) * 4, hipMemcpyHostToDevice))
    nmaxiter = 20
    call rocsparseCheck(rocsparse_scsritsv_solve(handle, c_loc(nmaxiter), c_loc(tol), c_loc(hist(1)), &
         rocsparse_operation_none, n, nnz, c_loc(alpha), descr, dVal, dRowPtr, dColInd, info, dB, dX, &
         rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    if (nmaxiter >= 20) then
      write(*,*) "FAILED! rocsparse_scsritsv_solve did not converge, iterations ", nmaxiter
      call exit(1)
    end if
    pos = -2
    stat = rocsparse_csritsv_zero_pivot(handle, descr, info, c_loc(pos))
    if (stat /= rocsparse_status_success .or. pos /= -1) then
      write(*,*) "FAILED! rocsparse_scsritsv_solve zero pivot: status ", stat, " position ", pos
      call exit(1)
    end if
    call hipCheck(hipMemcpy(c_loc(hX(1)), dX, int(4, c_size_t) * 4, hipMemcpyDeviceToHost))
    do i = 1, 4
      if (abs(hX(i) - (1.0_c_float)) > 1.0e-5_c_float) then
        write(*,*) "FAILED! rocsparse_scsritsv_solve: entry ", i, " = ", hX(i)
        call exit(1)
      end if
    end do

    ! Same solve with one free iteration between two stopping tests
    call hipCheck(hipMemcpy(dX, c_loc(hZero(1)), int(4, c_size_t) * 4, hipMemcpyHostToDevice))
    nmaxiter = 20
    call rocsparseCheck(rocsparse_scsritsv_solve_ex(handle, c_loc(nmaxiter), 1_c_int, c_loc(tol), c_loc(hist(1)), &
         rocsparse_operation_none, n, nnz, c_loc(alpha), descr, dVal, dRowPtr, dColInd, info, dB, dX, &
         rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    if (nmaxiter >= 20) then
      write(*,*) "FAILED! rocsparse_scsritsv_solve_ex did not converge, iterations ", nmaxiter
      call exit(1)
    end if
    call hipCheck(hipMemcpy(c_loc(hX(1)), dX, int(4, c_size_t) * 4, hipMemcpyDeviceToHost))
    do i = 1, 4
      if (abs(hX(i) - (1.0_c_float)) > 1.0e-5_c_float) then
        write(*,*) "FAILED! rocsparse_scsritsv_solve_ex: entry ", i, " = ", hX(i)
        call exit(1)
      end if
    end do
    call rocsparseCheck(rocsparse_csritsv_clear(handle, descr, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dBuf))
  end subroutine test_s

  subroutine test_d()
    real(c_double), target :: hVal(7), hB(4), hX(4), alpha
    type(c_ptr) :: dVal, dB, dX, dBuf, info
    integer(c_size_t), target :: bufSize
    integer(c_int), target :: pos
    integer(c_int) :: stat, i
    real(c_double), target :: tol, hist(64)
    integer(c_int), target :: nmaxiter
    real(c_double), target :: hZero(4)

    hVal = (/2.0_c_double, 1.0_c_double, 2.0_c_double, 1.0_c_double, &
         2.0_c_double, 1.0_c_double, 2.0_c_double/)
    hB = (/2.0_c_double, 3.0_c_double, 3.0_c_double, 3.0_c_double/)
    alpha = 1.0_c_double
    hZero = 0.0_c_double
    tol = 1.0e-10_c_double
    call hipCheck(hipMalloc(dVal, int(7, c_size_t) * 8))
    call hipCheck(hipMalloc(dB, int(4, c_size_t) * 8))
    call hipCheck(hipMalloc(dX, int(4, c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(7, c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dB, c_loc(hB(1)), int(4, c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_dcsritsv_buffer_size(handle, rocsparse_operation_none, n, nnz, descr, dVal, &
         dRowPtr, dColInd, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_dcsritsv_analysis(handle, rocsparse_operation_none, n, nnz, descr, dVal, &
         dRowPtr, dColInd, info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))

    ! Jacobi iterations from y = 0: exact after n steps for a triangular matrix
    call hipCheck(hipMemcpy(dX, c_loc(hZero(1)), int(4, c_size_t) * 8, hipMemcpyHostToDevice))
    nmaxiter = 20
    call rocsparseCheck(rocsparse_dcsritsv_solve(handle, c_loc(nmaxiter), c_loc(tol), c_loc(hist(1)), &
         rocsparse_operation_none, n, nnz, c_loc(alpha), descr, dVal, dRowPtr, dColInd, info, dB, dX, &
         rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    if (nmaxiter >= 20) then
      write(*,*) "FAILED! rocsparse_dcsritsv_solve did not converge, iterations ", nmaxiter
      call exit(1)
    end if
    pos = -2
    stat = rocsparse_csritsv_zero_pivot(handle, descr, info, c_loc(pos))
    if (stat /= rocsparse_status_success .or. pos /= -1) then
      write(*,*) "FAILED! rocsparse_dcsritsv_solve zero pivot: status ", stat, " position ", pos
      call exit(1)
    end if
    call hipCheck(hipMemcpy(c_loc(hX(1)), dX, int(4, c_size_t) * 8, hipMemcpyDeviceToHost))
    do i = 1, 4
      if (abs(hX(i) - (1.0_c_double)) > 1.0e-12_c_double) then
        write(*,*) "FAILED! rocsparse_dcsritsv_solve: entry ", i, " = ", hX(i)
        call exit(1)
      end if
    end do

    ! Same solve with one free iteration between two stopping tests
    call hipCheck(hipMemcpy(dX, c_loc(hZero(1)), int(4, c_size_t) * 8, hipMemcpyHostToDevice))
    nmaxiter = 20
    call rocsparseCheck(rocsparse_dcsritsv_solve_ex(handle, c_loc(nmaxiter), 1_c_int, c_loc(tol), c_loc(hist(1)), &
         rocsparse_operation_none, n, nnz, c_loc(alpha), descr, dVal, dRowPtr, dColInd, info, dB, dX, &
         rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    if (nmaxiter >= 20) then
      write(*,*) "FAILED! rocsparse_dcsritsv_solve_ex did not converge, iterations ", nmaxiter
      call exit(1)
    end if
    call hipCheck(hipMemcpy(c_loc(hX(1)), dX, int(4, c_size_t) * 8, hipMemcpyDeviceToHost))
    do i = 1, 4
      if (abs(hX(i) - (1.0_c_double)) > 1.0e-12_c_double) then
        write(*,*) "FAILED! rocsparse_dcsritsv_solve_ex: entry ", i, " = ", hX(i)
        call exit(1)
      end if
    end do
    call rocsparseCheck(rocsparse_csritsv_clear(handle, descr, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dBuf))
  end subroutine test_d

  subroutine test_c()
    complex(c_float_complex), target :: hVal(7), hB(4), hX(4), alpha
    type(c_ptr) :: dVal, dB, dX, dBuf, info
    integer(c_size_t), target :: bufSize
    integer(c_int), target :: pos
    integer(c_int) :: stat, i
    real(c_float), target :: tol, hist(64)
    integer(c_int), target :: nmaxiter
    complex(c_float_complex), target :: hZero(4)

    hVal = (/cmplx(2, 0, c_float), cmplx(0, 1, c_float), cmplx(2, 0, c_float), cmplx(0, 1, c_float), &
         cmplx(2, 0, c_float), cmplx(0, 1, c_float), cmplx(2, 0, c_float)/)
    hB = (/cmplx(2, 0, c_float), cmplx(2, 1, c_float), cmplx(2, 1, c_float), cmplx(2, 1, c_float)/)
    alpha = cmplx(1, 0, c_float)
    hZero = cmplx(0, 0, c_float)
    tol = 1.0e-5_c_float
    call hipCheck(hipMalloc(dVal, int(7, c_size_t) * 8))
    call hipCheck(hipMalloc(dB, int(4, c_size_t) * 8))
    call hipCheck(hipMalloc(dX, int(4, c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(7, c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dB, c_loc(hB(1)), int(4, c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_ccsritsv_buffer_size(handle, rocsparse_operation_none, n, nnz, descr, dVal, &
         dRowPtr, dColInd, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_ccsritsv_analysis(handle, rocsparse_operation_none, n, nnz, descr, dVal, &
         dRowPtr, dColInd, info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))

    ! Jacobi iterations from y = 0: exact after n steps for a triangular matrix
    call hipCheck(hipMemcpy(dX, c_loc(hZero(1)), int(4, c_size_t) * 8, hipMemcpyHostToDevice))
    nmaxiter = 20
    call rocsparseCheck(rocsparse_ccsritsv_solve(handle, c_loc(nmaxiter), c_loc(tol), c_loc(hist(1)), &
         rocsparse_operation_none, n, nnz, c_loc(alpha), descr, dVal, dRowPtr, dColInd, info, dB, dX, &
         rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    if (nmaxiter >= 20) then
      write(*,*) "FAILED! rocsparse_ccsritsv_solve did not converge, iterations ", nmaxiter
      call exit(1)
    end if
    pos = -2
    stat = rocsparse_csritsv_zero_pivot(handle, descr, info, c_loc(pos))
    if (stat /= rocsparse_status_success .or. pos /= -1) then
      write(*,*) "FAILED! rocsparse_ccsritsv_solve zero pivot: status ", stat, " position ", pos
      call exit(1)
    end if
    call hipCheck(hipMemcpy(c_loc(hX(1)), dX, int(4, c_size_t) * 8, hipMemcpyDeviceToHost))
    do i = 1, 4
      if (abs(hX(i) - (cmplx(1, 0, c_float))) > 1.0e-5_c_float) then
        write(*,*) "FAILED! rocsparse_ccsritsv_solve: entry ", i, " = ", hX(i)
        call exit(1)
      end if
    end do

    ! Same solve with one free iteration between two stopping tests
    call hipCheck(hipMemcpy(dX, c_loc(hZero(1)), int(4, c_size_t) * 8, hipMemcpyHostToDevice))
    nmaxiter = 20
    call rocsparseCheck(rocsparse_ccsritsv_solve_ex(handle, c_loc(nmaxiter), 1_c_int, c_loc(tol), c_loc(hist(1)), &
         rocsparse_operation_none, n, nnz, c_loc(alpha), descr, dVal, dRowPtr, dColInd, info, dB, dX, &
         rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    if (nmaxiter >= 20) then
      write(*,*) "FAILED! rocsparse_ccsritsv_solve_ex did not converge, iterations ", nmaxiter
      call exit(1)
    end if
    call hipCheck(hipMemcpy(c_loc(hX(1)), dX, int(4, c_size_t) * 8, hipMemcpyDeviceToHost))
    do i = 1, 4
      if (abs(hX(i) - (cmplx(1, 0, c_float))) > 1.0e-5_c_float) then
        write(*,*) "FAILED! rocsparse_ccsritsv_solve_ex: entry ", i, " = ", hX(i)
        call exit(1)
      end if
    end do
    call rocsparseCheck(rocsparse_csritsv_clear(handle, descr, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dBuf))
  end subroutine test_c

  subroutine test_z()
    complex(c_double_complex), target :: hVal(7), hB(4), hX(4), alpha
    type(c_ptr) :: dVal, dB, dX, dBuf, info
    integer(c_size_t), target :: bufSize
    integer(c_int), target :: pos
    integer(c_int) :: stat, i
    real(c_double), target :: tol, hist(64)
    integer(c_int), target :: nmaxiter
    complex(c_double_complex), target :: hZero(4)

    hVal = (/cmplx(2, 0, c_double), cmplx(0, 1, c_double), cmplx(2, 0, c_double), cmplx(0, 1, c_double), &
         cmplx(2, 0, c_double), cmplx(0, 1, c_double), cmplx(2, 0, c_double)/)
    hB = (/cmplx(2, 0, c_double), cmplx(2, 1, c_double), cmplx(2, 1, c_double), cmplx(2, 1, c_double)/)
    alpha = cmplx(1, 0, c_double)
    hZero = cmplx(0, 0, c_double)
    tol = 1.0e-10_c_double
    call hipCheck(hipMalloc(dVal, int(7, c_size_t) * 16))
    call hipCheck(hipMalloc(dB, int(4, c_size_t) * 16))
    call hipCheck(hipMalloc(dX, int(4, c_size_t) * 16))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(7, c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dB, c_loc(hB(1)), int(4, c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_zcsritsv_buffer_size(handle, rocsparse_operation_none, n, nnz, descr, dVal, &
         dRowPtr, dColInd, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_zcsritsv_analysis(handle, rocsparse_operation_none, n, nnz, descr, dVal, &
         dRowPtr, dColInd, info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))

    ! Jacobi iterations from y = 0: exact after n steps for a triangular matrix
    call hipCheck(hipMemcpy(dX, c_loc(hZero(1)), int(4, c_size_t) * 16, hipMemcpyHostToDevice))
    nmaxiter = 20
    call rocsparseCheck(rocsparse_zcsritsv_solve(handle, c_loc(nmaxiter), c_loc(tol), c_loc(hist(1)), &
         rocsparse_operation_none, n, nnz, c_loc(alpha), descr, dVal, dRowPtr, dColInd, info, dB, dX, &
         rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    if (nmaxiter >= 20) then
      write(*,*) "FAILED! rocsparse_zcsritsv_solve did not converge, iterations ", nmaxiter
      call exit(1)
    end if
    pos = -2
    stat = rocsparse_csritsv_zero_pivot(handle, descr, info, c_loc(pos))
    if (stat /= rocsparse_status_success .or. pos /= -1) then
      write(*,*) "FAILED! rocsparse_zcsritsv_solve zero pivot: status ", stat, " position ", pos
      call exit(1)
    end if
    call hipCheck(hipMemcpy(c_loc(hX(1)), dX, int(4, c_size_t) * 16, hipMemcpyDeviceToHost))
    do i = 1, 4
      if (abs(hX(i) - (cmplx(1, 0, c_double))) > 1.0e-12_c_double) then
        write(*,*) "FAILED! rocsparse_zcsritsv_solve: entry ", i, " = ", hX(i)
        call exit(1)
      end if
    end do

    ! Same solve with one free iteration between two stopping tests
    call hipCheck(hipMemcpy(dX, c_loc(hZero(1)), int(4, c_size_t) * 16, hipMemcpyHostToDevice))
    nmaxiter = 20
    call rocsparseCheck(rocsparse_zcsritsv_solve_ex(handle, c_loc(nmaxiter), 1_c_int, c_loc(tol), c_loc(hist(1)), &
         rocsparse_operation_none, n, nnz, c_loc(alpha), descr, dVal, dRowPtr, dColInd, info, dB, dX, &
         rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    if (nmaxiter >= 20) then
      write(*,*) "FAILED! rocsparse_zcsritsv_solve_ex did not converge, iterations ", nmaxiter
      call exit(1)
    end if
    call hipCheck(hipMemcpy(c_loc(hX(1)), dX, int(4, c_size_t) * 16, hipMemcpyDeviceToHost))
    do i = 1, 4
      if (abs(hX(i) - (cmplx(1, 0, c_double))) > 1.0e-12_c_double) then
        write(*,*) "FAILED! rocsparse_zcsritsv_solve_ex: entry ", i, " = ", hX(i)
        call exit(1)
      end if
    end do
    call rocsparseCheck(rocsparse_csritsv_clear(handle, descr, info))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dBuf))
  end subroutine test_z

end program rocsparse_csritsv_variants
