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
! rocSPARSE dense <-> sparse conversions in every precision (Fortran 2003)
!
! For s, d, c and z, starts from the 3x3 column-major dense matrix
!
!   A = [ 1 0 2 ]
!       [ 0 3 0 ]      (complex: entry k is k - k*i)
!       [ 4 0 5 ]
!
! and checks: Xnnz by rows (2,1,2) and by columns (2,1,2) with total 5,
! Xdense2csr, Xdense2csc and Xdense2coo against the hand-built CSR, CSC and COO
! arrays, then Xcsr2dense, Xcsc2dense and Xcoo2dense rebuild A exactly.
!!!!!!!!!!!!!!

program rocsparse_dense_conversion_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 3, n = 3, ld = 3, nnz = 5
  integer(c_int), parameter :: expCsrRow(4) = (/0, 2, 3, 5/), expCsrCol(5) = (/0, 2, 1, 0, 2/)
  integer(c_int), parameter :: expCscCol(4) = (/0, 2, 3, 5/), expCscRow(5) = (/0, 2, 1, 0, 2/)
  integer(c_int), parameter :: expCooRow(5) = (/0, 0, 1, 2, 2/)
  integer(c_int), parameter :: expPerRow(3) = (/2, 1, 2/), expPerCol(3) = (/2, 1, 2/)
  ! position in the CSR value order of each CSC entry
  integer, parameter :: cscOrder(5) = (/1, 4, 3, 2, 5/)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_dense_conversion_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(descr))

  call run_s()
  call run_d()
  call run_c()
  call run_z()

  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  write(*,*) "PASSED!"

contains

  subroutine check_int(what, got, expected, k)
    character(*), intent(in) :: what
    integer, intent(in) :: k
    integer(c_int), intent(in) :: got(k), expected(k)
    integer :: i

    do i = 1, k
      if (got(i) /= expected(i)) then
        write(*,*) "FAILED! ", what, "(", i, ") = ", got(i), " expected ", expected(i)
        call exit(1)
      end if
    end do
  end subroutine check_int

  subroutine fail(what, i)
    character(*), intent(in) :: what
    integer, intent(in) :: i

    write(*,*) "FAILED! ", what, " wrong value at ", i
    call exit(1)
  end subroutine fail

  subroutine run_s()
    real(c_float), target :: hA(9), hB(9), hVal(5), hExp(5)
    integer(c_int), target :: hPerRow(3), hPerCol(3), hRow(5), hCol(5), hPtr(4)
    integer(c_int), target :: nnzTot
    type(c_ptr) :: dA, dB, dPerRow, dPerCol, dCsrVal, dCsrRow, dCsrCol
    type(c_ptr) :: dCscVal, dCscCol, dCscRow, dCooVal, dCooRow, dCooCol
    integer :: i

    hExp(1) = real(1, c_float)
    hExp(2) = real(2, c_float)
    hExp(3) = real(3, c_float)
    hExp(4) = real(4, c_float)
    hExp(5) = real(5, c_float)
    hA = hExp(1) * 0
    hA(1) = hExp(1)
    hA(3) = hExp(4)
    hA(5) = hExp(3)
    hA(7) = hExp(2)
    hA(9) = hExp(5)

    call hipCheck(hipMalloc(dA, int(9*4, c_size_t)))
    call hipCheck(hipMalloc(dB, int(9*4, c_size_t)))
    call hipCheck(hipMalloc(dPerRow, int(3*4, c_size_t)))
    call hipCheck(hipMalloc(dPerCol, int(3*4, c_size_t)))
    call hipCheck(hipMalloc(dCsrVal, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCsrRow, int((m+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dCsrCol, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCscVal, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCscCol, int((n+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dCscRow, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCooVal, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCooRow, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCooCol, int(nnz*4, c_size_t)))
    call hipCheck(hipMemcpy(dA, c_loc(hA(1)), int(9*4, c_size_t), hipMemcpyHostToDevice))

    ! Nonzeros per row and per column, total returned on the host.
    nnzTot = -1
    call rocsparseCheck(rocsparse_snnz(handle, rocsparse_direction_row, m, n, descr, dA, ld, dPerRow, &
         c_loc(nnzTot)))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hPerRow(1)), dPerRow, int(3*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("snnz rows", hPerRow, expPerRow, 3)
    if (nnzTot /= nnz) call fail("snnz rows total", int(nnzTot))
    nnzTot = -1
    call rocsparseCheck(rocsparse_snnz(handle, rocsparse_direction_column, m, n, descr, dA, ld, dPerCol, &
         c_loc(nnzTot)))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hPerCol(1)), dPerCol, int(3*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("snnz columns", hPerCol, expPerCol, 3)
    if (nnzTot /= nnz) call fail("snnz columns total", int(nnzTot))

    ! Dense to CSR.
    call rocsparseCheck(rocsparse_sdense2csr(handle, m, n, descr, dA, ld, dPerRow, dCsrVal, dCsrRow, dCsrCol))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dCsrVal, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hPtr(1)), dCsrRow, int((m+1)*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hCol(1)), dCsrCol, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("sdense2csr row_ptr", hPtr, expCsrRow, 4)
    call check_int("sdense2csr col_ind", hCol, expCsrCol, 5)
    do i = 1, nnz
      if (abs(hVal(i) - hExp(i)) > 1.0e-5) call fail("sdense2csr", i)
    end do

    ! Dense to CSC.
    call rocsparseCheck(rocsparse_sdense2csc(handle, m, n, descr, dA, ld, dPerCol, dCscVal, dCscCol, dCscRow))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dCscVal, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hPtr(1)), dCscCol, int((n+1)*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hRow(1)), dCscRow, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("sdense2csc col_ptr", hPtr, expCscCol, 4)
    call check_int("sdense2csc row_ind", hRow, expCscRow, 5)
    do i = 1, nnz
      if (abs(hVal(i) - hExp(cscOrder(i))) > 1.0e-5) call fail("sdense2csc", i)
    end do

    ! Dense to COO (row-major order, same as CSR).
    call rocsparseCheck(rocsparse_sdense2coo(handle, m, n, descr, dA, ld, dPerRow, dCooVal, dCooRow, dCooCol))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dCooVal, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hRow(1)), dCooRow, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hCol(1)), dCooCol, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("sdense2coo row_ind", hRow, expCooRow, 5)
    call check_int("sdense2coo col_ind", hCol, expCsrCol, 5)
    do i = 1, nnz
      if (abs(hVal(i) - hExp(i)) > 1.0e-5) call fail("sdense2coo", i)
    end do

    ! Back to dense from each format.
    call hipCheck(hipMemset(dB, 0, int(9*4, c_size_t)))
    call rocsparseCheck(rocsparse_scsr2dense(handle, m, n, descr, dCsrVal, dCsrRow, dCsrCol, dB, ld))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, int(9*4, c_size_t), hipMemcpyDeviceToHost))
    do i = 1, 9
      if (abs(hB(i) - hA(i)) > 1.0e-5) call fail("scsr2dense", i)
    end do
    call hipCheck(hipMemset(dB, 0, int(9*4, c_size_t)))
    call rocsparseCheck(rocsparse_scsc2dense(handle, m, n, descr, dCscVal, dCscCol, dCscRow, dB, ld))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, int(9*4, c_size_t), hipMemcpyDeviceToHost))
    do i = 1, 9
      if (abs(hB(i) - hA(i)) > 1.0e-5) call fail("scsc2dense", i)
    end do
    call hipCheck(hipMemset(dB, 0, int(9*4, c_size_t)))
    call rocsparseCheck(rocsparse_scoo2dense(handle, m, n, nnz, descr, dCooVal, dCooRow, dCooCol, dB, ld))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, int(9*4, c_size_t), hipMemcpyDeviceToHost))
    do i = 1, 9
      if (abs(hB(i) - hA(i)) > 1.0e-5) call fail("scoo2dense", i)
    end do

    call hipCheck(hipFree(dCooCol))
    call hipCheck(hipFree(dCooRow))
    call hipCheck(hipFree(dCooVal))
    call hipCheck(hipFree(dCscRow))
    call hipCheck(hipFree(dCscCol))
    call hipCheck(hipFree(dCscVal))
    call hipCheck(hipFree(dCsrCol))
    call hipCheck(hipFree(dCsrRow))
    call hipCheck(hipFree(dCsrVal))
    call hipCheck(hipFree(dPerCol))
    call hipCheck(hipFree(dPerRow))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dA))
  end subroutine run_s

  subroutine run_d()
    real(c_double), target :: hA(9), hB(9), hVal(5), hExp(5)
    integer(c_int), target :: hPerRow(3), hPerCol(3), hRow(5), hCol(5), hPtr(4)
    integer(c_int), target :: nnzTot
    type(c_ptr) :: dA, dB, dPerRow, dPerCol, dCsrVal, dCsrRow, dCsrCol
    type(c_ptr) :: dCscVal, dCscCol, dCscRow, dCooVal, dCooRow, dCooCol
    integer :: i

    hExp(1) = real(1, c_double)
    hExp(2) = real(2, c_double)
    hExp(3) = real(3, c_double)
    hExp(4) = real(4, c_double)
    hExp(5) = real(5, c_double)
    hA = hExp(1) * 0
    hA(1) = hExp(1)
    hA(3) = hExp(4)
    hA(5) = hExp(3)
    hA(7) = hExp(2)
    hA(9) = hExp(5)

    call hipCheck(hipMalloc(dA, int(9*8, c_size_t)))
    call hipCheck(hipMalloc(dB, int(9*8, c_size_t)))
    call hipCheck(hipMalloc(dPerRow, int(3*4, c_size_t)))
    call hipCheck(hipMalloc(dPerCol, int(3*4, c_size_t)))
    call hipCheck(hipMalloc(dCsrVal, int(nnz*8, c_size_t)))
    call hipCheck(hipMalloc(dCsrRow, int((m+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dCsrCol, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCscVal, int(nnz*8, c_size_t)))
    call hipCheck(hipMalloc(dCscCol, int((n+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dCscRow, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCooVal, int(nnz*8, c_size_t)))
    call hipCheck(hipMalloc(dCooRow, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCooCol, int(nnz*4, c_size_t)))
    call hipCheck(hipMemcpy(dA, c_loc(hA(1)), int(9*8, c_size_t), hipMemcpyHostToDevice))

    ! Nonzeros per row and per column, total returned on the host.
    nnzTot = -1
    call rocsparseCheck(rocsparse_dnnz(handle, rocsparse_direction_row, m, n, descr, dA, ld, dPerRow, &
         c_loc(nnzTot)))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hPerRow(1)), dPerRow, int(3*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("dnnz rows", hPerRow, expPerRow, 3)
    if (nnzTot /= nnz) call fail("dnnz rows total", int(nnzTot))
    nnzTot = -1
    call rocsparseCheck(rocsparse_dnnz(handle, rocsparse_direction_column, m, n, descr, dA, ld, dPerCol, &
         c_loc(nnzTot)))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hPerCol(1)), dPerCol, int(3*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("dnnz columns", hPerCol, expPerCol, 3)
    if (nnzTot /= nnz) call fail("dnnz columns total", int(nnzTot))

    ! Dense to CSR.
    call rocsparseCheck(rocsparse_ddense2csr(handle, m, n, descr, dA, ld, dPerRow, dCsrVal, dCsrRow, dCsrCol))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dCsrVal, int(nnz*8, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hPtr(1)), dCsrRow, int((m+1)*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hCol(1)), dCsrCol, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("ddense2csr row_ptr", hPtr, expCsrRow, 4)
    call check_int("ddense2csr col_ind", hCol, expCsrCol, 5)
    do i = 1, nnz
      if (abs(hVal(i) - hExp(i)) > 1.0d-12) call fail("ddense2csr", i)
    end do

    ! Dense to CSC.
    call rocsparseCheck(rocsparse_ddense2csc(handle, m, n, descr, dA, ld, dPerCol, dCscVal, dCscCol, dCscRow))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dCscVal, int(nnz*8, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hPtr(1)), dCscCol, int((n+1)*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hRow(1)), dCscRow, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("ddense2csc col_ptr", hPtr, expCscCol, 4)
    call check_int("ddense2csc row_ind", hRow, expCscRow, 5)
    do i = 1, nnz
      if (abs(hVal(i) - hExp(cscOrder(i))) > 1.0d-12) call fail("ddense2csc", i)
    end do

    ! Dense to COO (row-major order, same as CSR).
    call rocsparseCheck(rocsparse_ddense2coo(handle, m, n, descr, dA, ld, dPerRow, dCooVal, dCooRow, dCooCol))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dCooVal, int(nnz*8, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hRow(1)), dCooRow, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hCol(1)), dCooCol, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("ddense2coo row_ind", hRow, expCooRow, 5)
    call check_int("ddense2coo col_ind", hCol, expCsrCol, 5)
    do i = 1, nnz
      if (abs(hVal(i) - hExp(i)) > 1.0d-12) call fail("ddense2coo", i)
    end do

    ! Back to dense from each format.
    call hipCheck(hipMemset(dB, 0, int(9*8, c_size_t)))
    call rocsparseCheck(rocsparse_dcsr2dense(handle, m, n, descr, dCsrVal, dCsrRow, dCsrCol, dB, ld))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, int(9*8, c_size_t), hipMemcpyDeviceToHost))
    do i = 1, 9
      if (abs(hB(i) - hA(i)) > 1.0d-12) call fail("dcsr2dense", i)
    end do
    call hipCheck(hipMemset(dB, 0, int(9*8, c_size_t)))
    call rocsparseCheck(rocsparse_dcsc2dense(handle, m, n, descr, dCscVal, dCscCol, dCscRow, dB, ld))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, int(9*8, c_size_t), hipMemcpyDeviceToHost))
    do i = 1, 9
      if (abs(hB(i) - hA(i)) > 1.0d-12) call fail("dcsc2dense", i)
    end do
    call hipCheck(hipMemset(dB, 0, int(9*8, c_size_t)))
    call rocsparseCheck(rocsparse_dcoo2dense(handle, m, n, nnz, descr, dCooVal, dCooRow, dCooCol, dB, ld))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, int(9*8, c_size_t), hipMemcpyDeviceToHost))
    do i = 1, 9
      if (abs(hB(i) - hA(i)) > 1.0d-12) call fail("dcoo2dense", i)
    end do

    call hipCheck(hipFree(dCooCol))
    call hipCheck(hipFree(dCooRow))
    call hipCheck(hipFree(dCooVal))
    call hipCheck(hipFree(dCscRow))
    call hipCheck(hipFree(dCscCol))
    call hipCheck(hipFree(dCscVal))
    call hipCheck(hipFree(dCsrCol))
    call hipCheck(hipFree(dCsrRow))
    call hipCheck(hipFree(dCsrVal))
    call hipCheck(hipFree(dPerCol))
    call hipCheck(hipFree(dPerRow))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dA))
  end subroutine run_d

  subroutine run_c()
    complex(c_float_complex), target :: hA(9), hB(9), hVal(5), hExp(5)
    integer(c_int), target :: hPerRow(3), hPerCol(3), hRow(5), hCol(5), hPtr(4)
    integer(c_int), target :: nnzTot
    type(c_ptr) :: dA, dB, dPerRow, dPerCol, dCsrVal, dCsrRow, dCsrCol
    type(c_ptr) :: dCscVal, dCscCol, dCscRow, dCooVal, dCooRow, dCooCol
    integer :: i

    hExp(1) = cmplx(1, -1, c_float)
    hExp(2) = cmplx(2, -2, c_float)
    hExp(3) = cmplx(3, -3, c_float)
    hExp(4) = cmplx(4, -4, c_float)
    hExp(5) = cmplx(5, -5, c_float)
    hA = hExp(1) * 0
    hA(1) = hExp(1)
    hA(3) = hExp(4)
    hA(5) = hExp(3)
    hA(7) = hExp(2)
    hA(9) = hExp(5)

    call hipCheck(hipMalloc(dA, int(9*8, c_size_t)))
    call hipCheck(hipMalloc(dB, int(9*8, c_size_t)))
    call hipCheck(hipMalloc(dPerRow, int(3*4, c_size_t)))
    call hipCheck(hipMalloc(dPerCol, int(3*4, c_size_t)))
    call hipCheck(hipMalloc(dCsrVal, int(nnz*8, c_size_t)))
    call hipCheck(hipMalloc(dCsrRow, int((m+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dCsrCol, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCscVal, int(nnz*8, c_size_t)))
    call hipCheck(hipMalloc(dCscCol, int((n+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dCscRow, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCooVal, int(nnz*8, c_size_t)))
    call hipCheck(hipMalloc(dCooRow, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCooCol, int(nnz*4, c_size_t)))
    call hipCheck(hipMemcpy(dA, c_loc(hA(1)), int(9*8, c_size_t), hipMemcpyHostToDevice))

    ! Nonzeros per row and per column, total returned on the host.
    nnzTot = -1
    call rocsparseCheck(rocsparse_cnnz(handle, rocsparse_direction_row, m, n, descr, dA, ld, dPerRow, &
         c_loc(nnzTot)))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hPerRow(1)), dPerRow, int(3*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("cnnz rows", hPerRow, expPerRow, 3)
    if (nnzTot /= nnz) call fail("cnnz rows total", int(nnzTot))
    nnzTot = -1
    call rocsparseCheck(rocsparse_cnnz(handle, rocsparse_direction_column, m, n, descr, dA, ld, dPerCol, &
         c_loc(nnzTot)))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hPerCol(1)), dPerCol, int(3*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("cnnz columns", hPerCol, expPerCol, 3)
    if (nnzTot /= nnz) call fail("cnnz columns total", int(nnzTot))

    ! Dense to CSR.
    call rocsparseCheck(rocsparse_cdense2csr(handle, m, n, descr, dA, ld, dPerRow, dCsrVal, dCsrRow, dCsrCol))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dCsrVal, int(nnz*8, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hPtr(1)), dCsrRow, int((m+1)*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hCol(1)), dCsrCol, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("cdense2csr row_ptr", hPtr, expCsrRow, 4)
    call check_int("cdense2csr col_ind", hCol, expCsrCol, 5)
    do i = 1, nnz
      if (abs(hVal(i) - hExp(i)) > 1.0e-5) call fail("cdense2csr", i)
    end do

    ! Dense to CSC.
    call rocsparseCheck(rocsparse_cdense2csc(handle, m, n, descr, dA, ld, dPerCol, dCscVal, dCscCol, dCscRow))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dCscVal, int(nnz*8, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hPtr(1)), dCscCol, int((n+1)*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hRow(1)), dCscRow, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("cdense2csc col_ptr", hPtr, expCscCol, 4)
    call check_int("cdense2csc row_ind", hRow, expCscRow, 5)
    do i = 1, nnz
      if (abs(hVal(i) - hExp(cscOrder(i))) > 1.0e-5) call fail("cdense2csc", i)
    end do

    ! Dense to COO (row-major order, same as CSR).
    call rocsparseCheck(rocsparse_cdense2coo(handle, m, n, descr, dA, ld, dPerRow, dCooVal, dCooRow, dCooCol))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dCooVal, int(nnz*8, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hRow(1)), dCooRow, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hCol(1)), dCooCol, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("cdense2coo row_ind", hRow, expCooRow, 5)
    call check_int("cdense2coo col_ind", hCol, expCsrCol, 5)
    do i = 1, nnz
      if (abs(hVal(i) - hExp(i)) > 1.0e-5) call fail("cdense2coo", i)
    end do

    ! Back to dense from each format.
    call hipCheck(hipMemset(dB, 0, int(9*8, c_size_t)))
    call rocsparseCheck(rocsparse_ccsr2dense(handle, m, n, descr, dCsrVal, dCsrRow, dCsrCol, dB, ld))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, int(9*8, c_size_t), hipMemcpyDeviceToHost))
    do i = 1, 9
      if (abs(hB(i) - hA(i)) > 1.0e-5) call fail("ccsr2dense", i)
    end do
    call hipCheck(hipMemset(dB, 0, int(9*8, c_size_t)))
    call rocsparseCheck(rocsparse_ccsc2dense(handle, m, n, descr, dCscVal, dCscCol, dCscRow, dB, ld))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, int(9*8, c_size_t), hipMemcpyDeviceToHost))
    do i = 1, 9
      if (abs(hB(i) - hA(i)) > 1.0e-5) call fail("ccsc2dense", i)
    end do
    call hipCheck(hipMemset(dB, 0, int(9*8, c_size_t)))
    call rocsparseCheck(rocsparse_ccoo2dense(handle, m, n, nnz, descr, dCooVal, dCooRow, dCooCol, dB, ld))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, int(9*8, c_size_t), hipMemcpyDeviceToHost))
    do i = 1, 9
      if (abs(hB(i) - hA(i)) > 1.0e-5) call fail("ccoo2dense", i)
    end do

    call hipCheck(hipFree(dCooCol))
    call hipCheck(hipFree(dCooRow))
    call hipCheck(hipFree(dCooVal))
    call hipCheck(hipFree(dCscRow))
    call hipCheck(hipFree(dCscCol))
    call hipCheck(hipFree(dCscVal))
    call hipCheck(hipFree(dCsrCol))
    call hipCheck(hipFree(dCsrRow))
    call hipCheck(hipFree(dCsrVal))
    call hipCheck(hipFree(dPerCol))
    call hipCheck(hipFree(dPerRow))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dA))
  end subroutine run_c

  subroutine run_z()
    complex(c_double_complex), target :: hA(9), hB(9), hVal(5), hExp(5)
    integer(c_int), target :: hPerRow(3), hPerCol(3), hRow(5), hCol(5), hPtr(4)
    integer(c_int), target :: nnzTot
    type(c_ptr) :: dA, dB, dPerRow, dPerCol, dCsrVal, dCsrRow, dCsrCol
    type(c_ptr) :: dCscVal, dCscCol, dCscRow, dCooVal, dCooRow, dCooCol
    integer :: i

    hExp(1) = cmplx(1, -1, c_double)
    hExp(2) = cmplx(2, -2, c_double)
    hExp(3) = cmplx(3, -3, c_double)
    hExp(4) = cmplx(4, -4, c_double)
    hExp(5) = cmplx(5, -5, c_double)
    hA = hExp(1) * 0
    hA(1) = hExp(1)
    hA(3) = hExp(4)
    hA(5) = hExp(3)
    hA(7) = hExp(2)
    hA(9) = hExp(5)

    call hipCheck(hipMalloc(dA, int(9*16, c_size_t)))
    call hipCheck(hipMalloc(dB, int(9*16, c_size_t)))
    call hipCheck(hipMalloc(dPerRow, int(3*4, c_size_t)))
    call hipCheck(hipMalloc(dPerCol, int(3*4, c_size_t)))
    call hipCheck(hipMalloc(dCsrVal, int(nnz*16, c_size_t)))
    call hipCheck(hipMalloc(dCsrRow, int((m+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dCsrCol, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCscVal, int(nnz*16, c_size_t)))
    call hipCheck(hipMalloc(dCscCol, int((n+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dCscRow, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCooVal, int(nnz*16, c_size_t)))
    call hipCheck(hipMalloc(dCooRow, int(nnz*4, c_size_t)))
    call hipCheck(hipMalloc(dCooCol, int(nnz*4, c_size_t)))
    call hipCheck(hipMemcpy(dA, c_loc(hA(1)), int(9*16, c_size_t), hipMemcpyHostToDevice))

    ! Nonzeros per row and per column, total returned on the host.
    nnzTot = -1
    call rocsparseCheck(rocsparse_znnz(handle, rocsparse_direction_row, m, n, descr, dA, ld, dPerRow, &
         c_loc(nnzTot)))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hPerRow(1)), dPerRow, int(3*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("znnz rows", hPerRow, expPerRow, 3)
    if (nnzTot /= nnz) call fail("znnz rows total", int(nnzTot))
    nnzTot = -1
    call rocsparseCheck(rocsparse_znnz(handle, rocsparse_direction_column, m, n, descr, dA, ld, dPerCol, &
         c_loc(nnzTot)))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hPerCol(1)), dPerCol, int(3*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("znnz columns", hPerCol, expPerCol, 3)
    if (nnzTot /= nnz) call fail("znnz columns total", int(nnzTot))

    ! Dense to CSR.
    call rocsparseCheck(rocsparse_zdense2csr(handle, m, n, descr, dA, ld, dPerRow, dCsrVal, dCsrRow, dCsrCol))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dCsrVal, int(nnz*16, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hPtr(1)), dCsrRow, int((m+1)*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hCol(1)), dCsrCol, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("zdense2csr row_ptr", hPtr, expCsrRow, 4)
    call check_int("zdense2csr col_ind", hCol, expCsrCol, 5)
    do i = 1, nnz
      if (abs(hVal(i) - hExp(i)) > 1.0d-12) call fail("zdense2csr", i)
    end do

    ! Dense to CSC.
    call rocsparseCheck(rocsparse_zdense2csc(handle, m, n, descr, dA, ld, dPerCol, dCscVal, dCscCol, dCscRow))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dCscVal, int(nnz*16, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hPtr(1)), dCscCol, int((n+1)*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hRow(1)), dCscRow, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("zdense2csc col_ptr", hPtr, expCscCol, 4)
    call check_int("zdense2csc row_ind", hRow, expCscRow, 5)
    do i = 1, nnz
      if (abs(hVal(i) - hExp(cscOrder(i))) > 1.0d-12) call fail("zdense2csc", i)
    end do

    ! Dense to COO (row-major order, same as CSR).
    call rocsparseCheck(rocsparse_zdense2coo(handle, m, n, descr, dA, ld, dPerRow, dCooVal, dCooRow, dCooCol))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dCooVal, int(nnz*16, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hRow(1)), dCooRow, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hCol(1)), dCooCol, int(nnz*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("zdense2coo row_ind", hRow, expCooRow, 5)
    call check_int("zdense2coo col_ind", hCol, expCsrCol, 5)
    do i = 1, nnz
      if (abs(hVal(i) - hExp(i)) > 1.0d-12) call fail("zdense2coo", i)
    end do

    ! Back to dense from each format.
    call hipCheck(hipMemset(dB, 0, int(9*16, c_size_t)))
    call rocsparseCheck(rocsparse_zcsr2dense(handle, m, n, descr, dCsrVal, dCsrRow, dCsrCol, dB, ld))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, int(9*16, c_size_t), hipMemcpyDeviceToHost))
    do i = 1, 9
      if (abs(hB(i) - hA(i)) > 1.0d-12) call fail("zcsr2dense", i)
    end do
    call hipCheck(hipMemset(dB, 0, int(9*16, c_size_t)))
    call rocsparseCheck(rocsparse_zcsc2dense(handle, m, n, descr, dCscVal, dCscCol, dCscRow, dB, ld))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, int(9*16, c_size_t), hipMemcpyDeviceToHost))
    do i = 1, 9
      if (abs(hB(i) - hA(i)) > 1.0d-12) call fail("zcsc2dense", i)
    end do
    call hipCheck(hipMemset(dB, 0, int(9*16, c_size_t)))
    call rocsparseCheck(rocsparse_zcoo2dense(handle, m, n, nnz, descr, dCooVal, dCooRow, dCooCol, dB, ld))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hB(1)), dB, int(9*16, c_size_t), hipMemcpyDeviceToHost))
    do i = 1, 9
      if (abs(hB(i) - hA(i)) > 1.0d-12) call fail("zcoo2dense", i)
    end do

    call hipCheck(hipFree(dCooCol))
    call hipCheck(hipFree(dCooRow))
    call hipCheck(hipFree(dCooVal))
    call hipCheck(hipFree(dCscRow))
    call hipCheck(hipFree(dCscCol))
    call hipCheck(hipFree(dCscVal))
    call hipCheck(hipFree(dCsrCol))
    call hipCheck(hipFree(dCsrRow))
    call hipCheck(hipFree(dCsrVal))
    call hipCheck(hipFree(dPerCol))
    call hipCheck(hipFree(dPerRow))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dA))
  end subroutine run_z

end program rocsparse_dense_conversion_variants
