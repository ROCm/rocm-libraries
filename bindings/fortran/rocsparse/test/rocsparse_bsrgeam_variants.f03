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
! rocSPARSE BSR matrix addition in every precision (Fortran 2003)
!
! For s, d, c and z: C = alpha*A + beta*B for 2x2 block matrices of 2x2
! blocks (row direction), A with blocks (0,0) and (1,1), B with blocks (0,1)
! and (1,1), small integer (complex) entries, alpha = 2+i and beta = 3-i (2
! and 3 in the real precisions). rocsparse_bsrgeam_nnzb gives the row pointers
! and the 3 blocks of C, rocsparse_Xbsrgeam the column indices and values,
! all checked against the sums computed on the host.
!!!!!!!!!!!!!!

program rocsparse_bsrgeam_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  type(c_ptr) :: handle = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_bsrgeam_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call run_s(handle)
  call run_d(handle)
  call run_c(handle)
  call run_z(handle)
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  write(*,*) "PASSED!"

contains

  ! Fails when the relative error of entry i is above tol.
  subroutine check(what, i, err, tol)
    character(*), intent(in) :: what
    integer, intent(in) :: i
    real(c_double), intent(in) :: err, tol

    if (err > tol) then
      write(*,*) "FAILED! ", what, ": entry ", i, " relative error ", err
      call exit(1)
    end if
  end subroutine check

  ! Fails when an integer output differs from the expected value.
  subroutine checki(what, i, got, expected)
    character(*), intent(in) :: what
    integer, intent(in) :: i
    integer(c_int), intent(in) :: got, expected

    if (got /= expected) then
      write(*,*) "FAILED! ", what, ": entry ", i, " is ", got, " expected ", expected
      call exit(1)
    end if
  end subroutine checki

  ! C = alpha*A + beta*B through bsrgeam_nnzb and sbsrgeam.
  subroutine run_s(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_float
    integer(c_int), parameter :: mb = 2, bd = 2, nnzbA = 2, nnzbB = 2, nnzbE = 3
    integer(c_size_t), parameter :: es = 4
    real(c_double), parameter :: tol = 1.0d-4
    integer(c_int), target :: hrpA(mb+1), hciA(nnzbA), hrpB(mb+1), hciB(nnzbB)
    integer(c_int), target :: hrpC(mb+1), hciC(nnzbE), nnzbC
    integer(c_int) :: erp(mb+1), eci(nnzbE)
    real(wp), target :: hA(nnzbA*bd*bd), hB(nnzbB*bd*bd), hC(nnzbE*bd*bd), alpha, beta
    real(wp) :: eC(nnzbE*bd*bd)
    type(c_ptr) :: descrA = c_null_ptr, descrB = c_null_ptr, descrC = c_null_ptr
    type(c_ptr) :: drpA = c_null_ptr, dciA = c_null_ptr, dvalA = c_null_ptr
    type(c_ptr) :: drpB = c_null_ptr, dciB = c_null_ptr, dvalB = c_null_ptr
    type(c_ptr) :: drpC = c_null_ptr, dciC = c_null_ptr, dvalC = c_null_ptr
    integer :: i

    ! A has blocks (0,0) and (1,1), B has blocks (0,1) and (1,1), blocks stored row by row
    hrpA = (/0, 1, 2/)
    hciA = (/0, 1/)
    hrpB = (/0, 1, 2/)
    hciB = (/1, 1/)
    erp = (/0, 2, 3/)
    eci = (/0, 1, 1/)
    do i = 1, nnzbA*bd*bd
      hA(i) = real(i, wp)
      hB(i) = real(i + 1, wp)
    end do
    alpha = real(2, wp)
    beta = real(3, wp)
    ! C(0,0) = alpha*A(0,0), C(0,1) = beta*B(0,1), C(1,1) = alpha*A(1,1) + beta*B(1,1)
    eC(1:4) = alpha*hA(1:4)
    eC(5:8) = beta*hB(1:4)
    eC(9:12) = alpha*hA(5:8) + beta*hB(5:8)

    call rocsparseCheck(rocsparse_create_mat_descr(descrA))
    call rocsparseCheck(rocsparse_create_mat_descr(descrB))
    call rocsparseCheck(rocsparse_create_mat_descr(descrC))

    call hipCheck(hipMalloc(drpA, (mb+1)*4_c_size_t))
    call hipCheck(hipMalloc(dciA, nnzbA*4_c_size_t))
    call hipCheck(hipMalloc(dvalA, nnzbA*bd*bd*es))
    call hipCheck(hipMalloc(drpB, (mb+1)*4_c_size_t))
    call hipCheck(hipMalloc(dciB, nnzbB*4_c_size_t))
    call hipCheck(hipMalloc(dvalB, nnzbB*bd*bd*es))
    call hipCheck(hipMalloc(drpC, (mb+1)*4_c_size_t))
    call hipCheck(hipMemcpy(drpA, c_loc(hrpA(1)), (mb+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dciA, c_loc(hciA(1)), nnzbA*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dvalA, c_loc(hA(1)), nnzbA*bd*bd*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(drpB, c_loc(hrpB(1)), (mb+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dciB, c_loc(hciB(1)), nnzbB*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dvalB, c_loc(hB(1)), nnzbB*bd*bd*es, hipMemcpyHostToDevice))

    call rocsparseCheck(rocsparse_bsrgeam_nnzb(handle, rocsparse_direction_row, mb, mb, bd, &
         descrA, nnzbA, drpA, dciA, descrB, nnzbB, drpB, dciB, descrC, drpC, c_loc(nnzbC)))
    call checki("rocsparse_bsrgeam_nnzb nnzb_C", 1, nnzbC, nnzbE)
    call hipCheck(hipMalloc(dciC, nnzbE*4_c_size_t))
    call hipCheck(hipMalloc(dvalC, nnzbE*bd*bd*es))

    call rocsparseCheck(rocsparse_sbsrgeam(handle, rocsparse_direction_row, mb, mb, bd, &
         c_loc(alpha), descrA, nnzbA, dvalA, drpA, dciA, c_loc(beta), descrB, nnzbB, dvalB, drpB, dciB, &
         descrC, dvalC, drpC, dciC))
    call hipCheck(hipDeviceSynchronize())

    call hipCheck(hipMemcpy(c_loc(hrpC(1)), drpC, (mb+1)*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hciC(1)), dciC, nnzbE*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hC(1)), dvalC, nnzbE*bd*bd*es, hipMemcpyDeviceToHost))
    do i = 1, mb + 1
      call checki("rocsparse_bsrgeam_nnzb row_ptr_C", i, hrpC(i), erp(i))
    end do
    do i = 1, nnzbE
      call checki("rocsparse_sbsrgeam col_ind_C", i, hciC(i), eci(i))
    end do
    do i = 1, nnzbE*bd*bd
      call check("rocsparse_sbsrgeam", i, real(abs(hC(i) - eC(i)) / max(1.0_wp, abs(eC(i))), c_double), tol)
    end do

    call hipCheck(hipFree(drpA))
    call hipCheck(hipFree(dciA))
    call hipCheck(hipFree(dvalA))
    call hipCheck(hipFree(drpB))
    call hipCheck(hipFree(dciB))
    call hipCheck(hipFree(dvalB))
    call hipCheck(hipFree(drpC))
    call hipCheck(hipFree(dciC))
    call hipCheck(hipFree(dvalC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrB))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  end subroutine run_s

  ! C = alpha*A + beta*B through bsrgeam_nnzb and dbsrgeam.
  subroutine run_d(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_double
    integer(c_int), parameter :: mb = 2, bd = 2, nnzbA = 2, nnzbB = 2, nnzbE = 3
    integer(c_size_t), parameter :: es = 8
    real(c_double), parameter :: tol = 1.0d-10
    integer(c_int), target :: hrpA(mb+1), hciA(nnzbA), hrpB(mb+1), hciB(nnzbB)
    integer(c_int), target :: hrpC(mb+1), hciC(nnzbE), nnzbC
    integer(c_int) :: erp(mb+1), eci(nnzbE)
    real(wp), target :: hA(nnzbA*bd*bd), hB(nnzbB*bd*bd), hC(nnzbE*bd*bd), alpha, beta
    real(wp) :: eC(nnzbE*bd*bd)
    type(c_ptr) :: descrA = c_null_ptr, descrB = c_null_ptr, descrC = c_null_ptr
    type(c_ptr) :: drpA = c_null_ptr, dciA = c_null_ptr, dvalA = c_null_ptr
    type(c_ptr) :: drpB = c_null_ptr, dciB = c_null_ptr, dvalB = c_null_ptr
    type(c_ptr) :: drpC = c_null_ptr, dciC = c_null_ptr, dvalC = c_null_ptr
    integer :: i

    ! A has blocks (0,0) and (1,1), B has blocks (0,1) and (1,1), blocks stored row by row
    hrpA = (/0, 1, 2/)
    hciA = (/0, 1/)
    hrpB = (/0, 1, 2/)
    hciB = (/1, 1/)
    erp = (/0, 2, 3/)
    eci = (/0, 1, 1/)
    do i = 1, nnzbA*bd*bd
      hA(i) = real(i, wp)
      hB(i) = real(i + 1, wp)
    end do
    alpha = real(2, wp)
    beta = real(3, wp)
    ! C(0,0) = alpha*A(0,0), C(0,1) = beta*B(0,1), C(1,1) = alpha*A(1,1) + beta*B(1,1)
    eC(1:4) = alpha*hA(1:4)
    eC(5:8) = beta*hB(1:4)
    eC(9:12) = alpha*hA(5:8) + beta*hB(5:8)

    call rocsparseCheck(rocsparse_create_mat_descr(descrA))
    call rocsparseCheck(rocsparse_create_mat_descr(descrB))
    call rocsparseCheck(rocsparse_create_mat_descr(descrC))

    call hipCheck(hipMalloc(drpA, (mb+1)*4_c_size_t))
    call hipCheck(hipMalloc(dciA, nnzbA*4_c_size_t))
    call hipCheck(hipMalloc(dvalA, nnzbA*bd*bd*es))
    call hipCheck(hipMalloc(drpB, (mb+1)*4_c_size_t))
    call hipCheck(hipMalloc(dciB, nnzbB*4_c_size_t))
    call hipCheck(hipMalloc(dvalB, nnzbB*bd*bd*es))
    call hipCheck(hipMalloc(drpC, (mb+1)*4_c_size_t))
    call hipCheck(hipMemcpy(drpA, c_loc(hrpA(1)), (mb+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dciA, c_loc(hciA(1)), nnzbA*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dvalA, c_loc(hA(1)), nnzbA*bd*bd*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(drpB, c_loc(hrpB(1)), (mb+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dciB, c_loc(hciB(1)), nnzbB*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dvalB, c_loc(hB(1)), nnzbB*bd*bd*es, hipMemcpyHostToDevice))

    call rocsparseCheck(rocsparse_bsrgeam_nnzb(handle, rocsparse_direction_row, mb, mb, bd, &
         descrA, nnzbA, drpA, dciA, descrB, nnzbB, drpB, dciB, descrC, drpC, c_loc(nnzbC)))
    call checki("rocsparse_bsrgeam_nnzb nnzb_C", 1, nnzbC, nnzbE)
    call hipCheck(hipMalloc(dciC, nnzbE*4_c_size_t))
    call hipCheck(hipMalloc(dvalC, nnzbE*bd*bd*es))

    call rocsparseCheck(rocsparse_dbsrgeam(handle, rocsparse_direction_row, mb, mb, bd, &
         c_loc(alpha), descrA, nnzbA, dvalA, drpA, dciA, c_loc(beta), descrB, nnzbB, dvalB, drpB, dciB, &
         descrC, dvalC, drpC, dciC))
    call hipCheck(hipDeviceSynchronize())

    call hipCheck(hipMemcpy(c_loc(hrpC(1)), drpC, (mb+1)*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hciC(1)), dciC, nnzbE*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hC(1)), dvalC, nnzbE*bd*bd*es, hipMemcpyDeviceToHost))
    do i = 1, mb + 1
      call checki("rocsparse_bsrgeam_nnzb row_ptr_C", i, hrpC(i), erp(i))
    end do
    do i = 1, nnzbE
      call checki("rocsparse_dbsrgeam col_ind_C", i, hciC(i), eci(i))
    end do
    do i = 1, nnzbE*bd*bd
      call check("rocsparse_dbsrgeam", i, real(abs(hC(i) - eC(i)) / max(1.0_wp, abs(eC(i))), c_double), tol)
    end do

    call hipCheck(hipFree(drpA))
    call hipCheck(hipFree(dciA))
    call hipCheck(hipFree(dvalA))
    call hipCheck(hipFree(drpB))
    call hipCheck(hipFree(dciB))
    call hipCheck(hipFree(dvalB))
    call hipCheck(hipFree(drpC))
    call hipCheck(hipFree(dciC))
    call hipCheck(hipFree(dvalC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrB))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  end subroutine run_d

  ! C = alpha*A + beta*B through bsrgeam_nnzb and cbsrgeam.
  subroutine run_c(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_float
    integer(c_int), parameter :: mb = 2, bd = 2, nnzbA = 2, nnzbB = 2, nnzbE = 3
    integer(c_size_t), parameter :: es = 8
    real(c_double), parameter :: tol = 1.0d-4
    integer(c_int), target :: hrpA(mb+1), hciA(nnzbA), hrpB(mb+1), hciB(nnzbB)
    integer(c_int), target :: hrpC(mb+1), hciC(nnzbE), nnzbC
    integer(c_int) :: erp(mb+1), eci(nnzbE)
    complex(wp), target :: hA(nnzbA*bd*bd), hB(nnzbB*bd*bd), hC(nnzbE*bd*bd), alpha, beta
    complex(wp) :: eC(nnzbE*bd*bd)
    type(c_ptr) :: descrA = c_null_ptr, descrB = c_null_ptr, descrC = c_null_ptr
    type(c_ptr) :: drpA = c_null_ptr, dciA = c_null_ptr, dvalA = c_null_ptr
    type(c_ptr) :: drpB = c_null_ptr, dciB = c_null_ptr, dvalB = c_null_ptr
    type(c_ptr) :: drpC = c_null_ptr, dciC = c_null_ptr, dvalC = c_null_ptr
    integer :: i

    ! A has blocks (0,0) and (1,1), B has blocks (0,1) and (1,1), blocks stored row by row
    hrpA = (/0, 1, 2/)
    hciA = (/0, 1/)
    hrpB = (/0, 1, 2/)
    hciB = (/1, 1/)
    erp = (/0, 2, 3/)
    eci = (/0, 1, 1/)
    do i = 1, nnzbA*bd*bd
      hA(i) = cmplx(i, 1 - i, wp)
      hB(i) = cmplx(i + 1, 2, wp)
    end do
    alpha = cmplx(2, 1, wp)
    beta = cmplx(3, -1, wp)
    ! C(0,0) = alpha*A(0,0), C(0,1) = beta*B(0,1), C(1,1) = alpha*A(1,1) + beta*B(1,1)
    eC(1:4) = alpha*hA(1:4)
    eC(5:8) = beta*hB(1:4)
    eC(9:12) = alpha*hA(5:8) + beta*hB(5:8)

    call rocsparseCheck(rocsparse_create_mat_descr(descrA))
    call rocsparseCheck(rocsparse_create_mat_descr(descrB))
    call rocsparseCheck(rocsparse_create_mat_descr(descrC))

    call hipCheck(hipMalloc(drpA, (mb+1)*4_c_size_t))
    call hipCheck(hipMalloc(dciA, nnzbA*4_c_size_t))
    call hipCheck(hipMalloc(dvalA, nnzbA*bd*bd*es))
    call hipCheck(hipMalloc(drpB, (mb+1)*4_c_size_t))
    call hipCheck(hipMalloc(dciB, nnzbB*4_c_size_t))
    call hipCheck(hipMalloc(dvalB, nnzbB*bd*bd*es))
    call hipCheck(hipMalloc(drpC, (mb+1)*4_c_size_t))
    call hipCheck(hipMemcpy(drpA, c_loc(hrpA(1)), (mb+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dciA, c_loc(hciA(1)), nnzbA*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dvalA, c_loc(hA(1)), nnzbA*bd*bd*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(drpB, c_loc(hrpB(1)), (mb+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dciB, c_loc(hciB(1)), nnzbB*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dvalB, c_loc(hB(1)), nnzbB*bd*bd*es, hipMemcpyHostToDevice))

    call rocsparseCheck(rocsparse_bsrgeam_nnzb(handle, rocsparse_direction_row, mb, mb, bd, &
         descrA, nnzbA, drpA, dciA, descrB, nnzbB, drpB, dciB, descrC, drpC, c_loc(nnzbC)))
    call checki("rocsparse_bsrgeam_nnzb nnzb_C", 1, nnzbC, nnzbE)
    call hipCheck(hipMalloc(dciC, nnzbE*4_c_size_t))
    call hipCheck(hipMalloc(dvalC, nnzbE*bd*bd*es))

    call rocsparseCheck(rocsparse_cbsrgeam(handle, rocsparse_direction_row, mb, mb, bd, &
         c_loc(alpha), descrA, nnzbA, dvalA, drpA, dciA, c_loc(beta), descrB, nnzbB, dvalB, drpB, dciB, &
         descrC, dvalC, drpC, dciC))
    call hipCheck(hipDeviceSynchronize())

    call hipCheck(hipMemcpy(c_loc(hrpC(1)), drpC, (mb+1)*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hciC(1)), dciC, nnzbE*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hC(1)), dvalC, nnzbE*bd*bd*es, hipMemcpyDeviceToHost))
    do i = 1, mb + 1
      call checki("rocsparse_bsrgeam_nnzb row_ptr_C", i, hrpC(i), erp(i))
    end do
    do i = 1, nnzbE
      call checki("rocsparse_cbsrgeam col_ind_C", i, hciC(i), eci(i))
    end do
    do i = 1, nnzbE*bd*bd
      call check("rocsparse_cbsrgeam", i, real(abs(hC(i) - eC(i)) / max(1.0_wp, abs(eC(i))), c_double), tol)
    end do

    call hipCheck(hipFree(drpA))
    call hipCheck(hipFree(dciA))
    call hipCheck(hipFree(dvalA))
    call hipCheck(hipFree(drpB))
    call hipCheck(hipFree(dciB))
    call hipCheck(hipFree(dvalB))
    call hipCheck(hipFree(drpC))
    call hipCheck(hipFree(dciC))
    call hipCheck(hipFree(dvalC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrB))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  end subroutine run_c

  ! C = alpha*A + beta*B through bsrgeam_nnzb and zbsrgeam.
  subroutine run_z(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_double
    integer(c_int), parameter :: mb = 2, bd = 2, nnzbA = 2, nnzbB = 2, nnzbE = 3
    integer(c_size_t), parameter :: es = 16
    real(c_double), parameter :: tol = 1.0d-10
    integer(c_int), target :: hrpA(mb+1), hciA(nnzbA), hrpB(mb+1), hciB(nnzbB)
    integer(c_int), target :: hrpC(mb+1), hciC(nnzbE), nnzbC
    integer(c_int) :: erp(mb+1), eci(nnzbE)
    complex(wp), target :: hA(nnzbA*bd*bd), hB(nnzbB*bd*bd), hC(nnzbE*bd*bd), alpha, beta
    complex(wp) :: eC(nnzbE*bd*bd)
    type(c_ptr) :: descrA = c_null_ptr, descrB = c_null_ptr, descrC = c_null_ptr
    type(c_ptr) :: drpA = c_null_ptr, dciA = c_null_ptr, dvalA = c_null_ptr
    type(c_ptr) :: drpB = c_null_ptr, dciB = c_null_ptr, dvalB = c_null_ptr
    type(c_ptr) :: drpC = c_null_ptr, dciC = c_null_ptr, dvalC = c_null_ptr
    integer :: i

    ! A has blocks (0,0) and (1,1), B has blocks (0,1) and (1,1), blocks stored row by row
    hrpA = (/0, 1, 2/)
    hciA = (/0, 1/)
    hrpB = (/0, 1, 2/)
    hciB = (/1, 1/)
    erp = (/0, 2, 3/)
    eci = (/0, 1, 1/)
    do i = 1, nnzbA*bd*bd
      hA(i) = cmplx(i, 1 - i, wp)
      hB(i) = cmplx(i + 1, 2, wp)
    end do
    alpha = cmplx(2, 1, wp)
    beta = cmplx(3, -1, wp)
    ! C(0,0) = alpha*A(0,0), C(0,1) = beta*B(0,1), C(1,1) = alpha*A(1,1) + beta*B(1,1)
    eC(1:4) = alpha*hA(1:4)
    eC(5:8) = beta*hB(1:4)
    eC(9:12) = alpha*hA(5:8) + beta*hB(5:8)

    call rocsparseCheck(rocsparse_create_mat_descr(descrA))
    call rocsparseCheck(rocsparse_create_mat_descr(descrB))
    call rocsparseCheck(rocsparse_create_mat_descr(descrC))

    call hipCheck(hipMalloc(drpA, (mb+1)*4_c_size_t))
    call hipCheck(hipMalloc(dciA, nnzbA*4_c_size_t))
    call hipCheck(hipMalloc(dvalA, nnzbA*bd*bd*es))
    call hipCheck(hipMalloc(drpB, (mb+1)*4_c_size_t))
    call hipCheck(hipMalloc(dciB, nnzbB*4_c_size_t))
    call hipCheck(hipMalloc(dvalB, nnzbB*bd*bd*es))
    call hipCheck(hipMalloc(drpC, (mb+1)*4_c_size_t))
    call hipCheck(hipMemcpy(drpA, c_loc(hrpA(1)), (mb+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dciA, c_loc(hciA(1)), nnzbA*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dvalA, c_loc(hA(1)), nnzbA*bd*bd*es, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(drpB, c_loc(hrpB(1)), (mb+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dciB, c_loc(hciB(1)), nnzbB*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dvalB, c_loc(hB(1)), nnzbB*bd*bd*es, hipMemcpyHostToDevice))

    call rocsparseCheck(rocsparse_bsrgeam_nnzb(handle, rocsparse_direction_row, mb, mb, bd, &
         descrA, nnzbA, drpA, dciA, descrB, nnzbB, drpB, dciB, descrC, drpC, c_loc(nnzbC)))
    call checki("rocsparse_bsrgeam_nnzb nnzb_C", 1, nnzbC, nnzbE)
    call hipCheck(hipMalloc(dciC, nnzbE*4_c_size_t))
    call hipCheck(hipMalloc(dvalC, nnzbE*bd*bd*es))

    call rocsparseCheck(rocsparse_zbsrgeam(handle, rocsparse_direction_row, mb, mb, bd, &
         c_loc(alpha), descrA, nnzbA, dvalA, drpA, dciA, c_loc(beta), descrB, nnzbB, dvalB, drpB, dciB, &
         descrC, dvalC, drpC, dciC))
    call hipCheck(hipDeviceSynchronize())

    call hipCheck(hipMemcpy(c_loc(hrpC(1)), drpC, (mb+1)*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hciC(1)), dciC, nnzbE*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hC(1)), dvalC, nnzbE*bd*bd*es, hipMemcpyDeviceToHost))
    do i = 1, mb + 1
      call checki("rocsparse_bsrgeam_nnzb row_ptr_C", i, hrpC(i), erp(i))
    end do
    do i = 1, nnzbE
      call checki("rocsparse_zbsrgeam col_ind_C", i, hciC(i), eci(i))
    end do
    do i = 1, nnzbE*bd*bd
      call check("rocsparse_zbsrgeam", i, real(abs(hC(i) - eC(i)) / max(1.0_wp, abs(eC(i))), c_double), tol)
    end do

    call hipCheck(hipFree(drpA))
    call hipCheck(hipFree(dciA))
    call hipCheck(hipFree(dvalA))
    call hipCheck(hipFree(drpB))
    call hipCheck(hipFree(dciB))
    call hipCheck(hipFree(dvalB))
    call hipCheck(hipFree(drpC))
    call hipCheck(hipFree(dciC))
    call hipCheck(hipFree(dvalC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrB))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  end subroutine run_z

end program rocsparse_bsrgeam_variants
