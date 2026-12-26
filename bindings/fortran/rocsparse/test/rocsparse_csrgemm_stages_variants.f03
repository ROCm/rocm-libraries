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
! rocSPARSE csrgemm split into its symbolic and numeric stages (Fortran 2003)
!
! For s, d, c and z: C = alpha*A*A with A = s*[[1,0,2],[0,3,0],[4,0,5]]
! (s = 1+i for the complex precisions, 1 otherwise) and alpha = 2, beta null
! (no D term). rocsparse_Xcsrgemm_buffer_size and rocsparse_csrgemm_nnz give
! the workspace and the row pointers of C, rocsparse_csrgemm_symbolic fills
! its column indices and rocsparse_Xcsrgemm_numeric its values. The structure
! and alpha*s*s*[9,12,9,24,33] are checked on the host.
!!!!!!!!!!!!!!

program rocsparse_csrgemm_stages_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  type(c_ptr) :: handle = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_csrgemm_stages_variants' (Fortran 2003 interfaces) - "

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

  ! C = alpha*A*A through csrgemm_buffer_size, csrgemm_nnz, csrgemm_symbolic and scsrgemm_numeric.
  subroutine run_s(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_float
    integer(c_int), parameter :: m = 3, nnz_A = 5
    integer(c_size_t), parameter :: es = 4
    real(c_double), parameter :: tol = 1.0d-4
    integer(c_int), target :: hrp(m+1), hci(nnz_A)
    integer(c_int), target :: hrpC(m+1), hciC(nnz_A), nnzC
    integer(c_int) :: erp(m+1), eci(nnz_A)
    real(c_double) :: aval(nnz_A), cval(nnz_A)
    real(wp), target :: hA(nnz_A), hC(nnz_A), alpha
    real(wp) :: s
    type(c_ptr) :: descrA = c_null_ptr, descrB = c_null_ptr, descrC = c_null_ptr, info = c_null_ptr
    type(c_ptr) :: drp = c_null_ptr, dci = c_null_ptr, dval = c_null_ptr
    type(c_ptr) :: drpC = c_null_ptr, dciC = c_null_ptr, dvalC = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: i

    ! A = s*[[1,0,2],[0,3,0],[4,0,5]], A*A = s*s*[[9,0,12],[0,9,0],[24,0,33]]
    hrp = (/0, 2, 3, 5/)
    hci = (/0, 2, 1, 0, 2/)
    erp = (/0, 2, 3, 5/)
    eci = (/0, 2, 1, 0, 2/)
    aval = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0/)
    cval = (/9.0d0, 12.0d0, 9.0d0, 24.0d0, 33.0d0/)
    s = real(1, wp)
    alpha = real(2, wp)
    do i = 1, nnz_A
      hA(i) = s*real(aval(i), wp)
    end do

    call rocsparseCheck(rocsparse_create_mat_descr(descrA))
    call rocsparseCheck(rocsparse_create_mat_descr(descrB))
    call rocsparseCheck(rocsparse_create_mat_descr(descrC))
    call rocsparseCheck(rocsparse_create_mat_info(info))

    call hipCheck(hipMalloc(drp, (m+1)*4_c_size_t))
    call hipCheck(hipMalloc(dci, nnz_A*4_c_size_t))
    call hipCheck(hipMalloc(dval, nnz_A*es))
    call hipCheck(hipMalloc(drpC, (m+1)*4_c_size_t))
    call hipCheck(hipMemcpy(drp, c_loc(hrp(1)), (m+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dci, c_loc(hci(1)), nnz_A*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dval, c_loc(hA(1)), nnz_A*es, hipMemcpyHostToDevice))

    ! beta is null: no D term, C = alpha*A*B with B = A
    call rocsparseCheck(rocsparse_scsrgemm_buffer_size(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, c_loc(alpha), descrA, nnz_A, drp, dci, descrB, nnz_A, drp, dci, &
         c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, info, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))

    call rocsparseCheck(rocsparse_csrgemm_nnz(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, descrA, nnz_A, drp, dci, descrB, nnz_A, drp, dci, &
         c_null_ptr, 0, c_null_ptr, c_null_ptr, descrC, drpC, c_loc(nnzC), info, dbuf))
    call checki("rocsparse_csrgemm_nnz nnz_C", 1, nnzC, nnz_A)
    call hipCheck(hipMalloc(dciC, nnz_A*4_c_size_t))
    call hipCheck(hipMalloc(dvalC, nnz_A*es))

    ! Symbolic stage: column indices of C
    call rocsparseCheck(rocsparse_csrgemm_symbolic(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, descrA, nnz_A, drp, dci, descrB, nnz_A, drp, dci, &
         c_null_ptr, 0, c_null_ptr, c_null_ptr, descrC, nnzC, drpC, dciC, info, dbuf))

    ! Numeric stage: values of C on the structure found above
    call rocsparseCheck(rocsparse_scsrgemm_numeric(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, c_loc(alpha), descrA, nnz_A, dval, drp, dci, descrB, nnz_A, dval, drp, dci, &
         c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, c_null_ptr, &
         descrC, nnzC, dvalC, drpC, dciC, info, dbuf))
    call hipCheck(hipDeviceSynchronize())

    call hipCheck(hipMemcpy(c_loc(hrpC(1)), drpC, (m+1)*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hciC(1)), dciC, nnz_A*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hC(1)), dvalC, nnz_A*es, hipMemcpyDeviceToHost))
    do i = 1, m + 1
      call checki("rocsparse_csrgemm_nnz row_ptr_C", i, hrpC(i), erp(i))
    end do
    do i = 1, nnz_A
      call checki("rocsparse_csrgemm_symbolic col_ind_C", i, hciC(i), eci(i))
      call check("rocsparse_scsrgemm_numeric", i, &
           real(abs(hC(i) - alpha*s*s*real(cval(i), wp)) / max(1.0_wp, abs(alpha*s*s*real(cval(i), wp))), c_double), tol)
    end do

    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(drp))
    call hipCheck(hipFree(dci))
    call hipCheck(hipFree(dval))
    call hipCheck(hipFree(drpC))
    call hipCheck(hipFree(dciC))
    call hipCheck(hipFree(dvalC))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrB))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  end subroutine run_s

  ! C = alpha*A*A through csrgemm_buffer_size, csrgemm_nnz, csrgemm_symbolic and dcsrgemm_numeric.
  subroutine run_d(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_double
    integer(c_int), parameter :: m = 3, nnz_A = 5
    integer(c_size_t), parameter :: es = 8
    real(c_double), parameter :: tol = 1.0d-10
    integer(c_int), target :: hrp(m+1), hci(nnz_A)
    integer(c_int), target :: hrpC(m+1), hciC(nnz_A), nnzC
    integer(c_int) :: erp(m+1), eci(nnz_A)
    real(c_double) :: aval(nnz_A), cval(nnz_A)
    real(wp), target :: hA(nnz_A), hC(nnz_A), alpha
    real(wp) :: s
    type(c_ptr) :: descrA = c_null_ptr, descrB = c_null_ptr, descrC = c_null_ptr, info = c_null_ptr
    type(c_ptr) :: drp = c_null_ptr, dci = c_null_ptr, dval = c_null_ptr
    type(c_ptr) :: drpC = c_null_ptr, dciC = c_null_ptr, dvalC = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: i

    ! A = s*[[1,0,2],[0,3,0],[4,0,5]], A*A = s*s*[[9,0,12],[0,9,0],[24,0,33]]
    hrp = (/0, 2, 3, 5/)
    hci = (/0, 2, 1, 0, 2/)
    erp = (/0, 2, 3, 5/)
    eci = (/0, 2, 1, 0, 2/)
    aval = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0/)
    cval = (/9.0d0, 12.0d0, 9.0d0, 24.0d0, 33.0d0/)
    s = real(1, wp)
    alpha = real(2, wp)
    do i = 1, nnz_A
      hA(i) = s*real(aval(i), wp)
    end do

    call rocsparseCheck(rocsparse_create_mat_descr(descrA))
    call rocsparseCheck(rocsparse_create_mat_descr(descrB))
    call rocsparseCheck(rocsparse_create_mat_descr(descrC))
    call rocsparseCheck(rocsparse_create_mat_info(info))

    call hipCheck(hipMalloc(drp, (m+1)*4_c_size_t))
    call hipCheck(hipMalloc(dci, nnz_A*4_c_size_t))
    call hipCheck(hipMalloc(dval, nnz_A*es))
    call hipCheck(hipMalloc(drpC, (m+1)*4_c_size_t))
    call hipCheck(hipMemcpy(drp, c_loc(hrp(1)), (m+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dci, c_loc(hci(1)), nnz_A*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dval, c_loc(hA(1)), nnz_A*es, hipMemcpyHostToDevice))

    ! beta is null: no D term, C = alpha*A*B with B = A
    call rocsparseCheck(rocsparse_dcsrgemm_buffer_size(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, c_loc(alpha), descrA, nnz_A, drp, dci, descrB, nnz_A, drp, dci, &
         c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, info, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))

    call rocsparseCheck(rocsparse_csrgemm_nnz(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, descrA, nnz_A, drp, dci, descrB, nnz_A, drp, dci, &
         c_null_ptr, 0, c_null_ptr, c_null_ptr, descrC, drpC, c_loc(nnzC), info, dbuf))
    call checki("rocsparse_csrgemm_nnz nnz_C", 1, nnzC, nnz_A)
    call hipCheck(hipMalloc(dciC, nnz_A*4_c_size_t))
    call hipCheck(hipMalloc(dvalC, nnz_A*es))

    ! Symbolic stage: column indices of C
    call rocsparseCheck(rocsparse_csrgemm_symbolic(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, descrA, nnz_A, drp, dci, descrB, nnz_A, drp, dci, &
         c_null_ptr, 0, c_null_ptr, c_null_ptr, descrC, nnzC, drpC, dciC, info, dbuf))

    ! Numeric stage: values of C on the structure found above
    call rocsparseCheck(rocsparse_dcsrgemm_numeric(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, c_loc(alpha), descrA, nnz_A, dval, drp, dci, descrB, nnz_A, dval, drp, dci, &
         c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, c_null_ptr, &
         descrC, nnzC, dvalC, drpC, dciC, info, dbuf))
    call hipCheck(hipDeviceSynchronize())

    call hipCheck(hipMemcpy(c_loc(hrpC(1)), drpC, (m+1)*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hciC(1)), dciC, nnz_A*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hC(1)), dvalC, nnz_A*es, hipMemcpyDeviceToHost))
    do i = 1, m + 1
      call checki("rocsparse_csrgemm_nnz row_ptr_C", i, hrpC(i), erp(i))
    end do
    do i = 1, nnz_A
      call checki("rocsparse_csrgemm_symbolic col_ind_C", i, hciC(i), eci(i))
      call check("rocsparse_dcsrgemm_numeric", i, &
           real(abs(hC(i) - alpha*s*s*real(cval(i), wp)) / max(1.0_wp, abs(alpha*s*s*real(cval(i), wp))), c_double), tol)
    end do

    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(drp))
    call hipCheck(hipFree(dci))
    call hipCheck(hipFree(dval))
    call hipCheck(hipFree(drpC))
    call hipCheck(hipFree(dciC))
    call hipCheck(hipFree(dvalC))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrB))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  end subroutine run_d

  ! C = alpha*A*A through csrgemm_buffer_size, csrgemm_nnz, csrgemm_symbolic and ccsrgemm_numeric.
  subroutine run_c(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_float
    integer(c_int), parameter :: m = 3, nnz_A = 5
    integer(c_size_t), parameter :: es = 8
    real(c_double), parameter :: tol = 1.0d-4
    integer(c_int), target :: hrp(m+1), hci(nnz_A)
    integer(c_int), target :: hrpC(m+1), hciC(nnz_A), nnzC
    integer(c_int) :: erp(m+1), eci(nnz_A)
    real(c_double) :: aval(nnz_A), cval(nnz_A)
    complex(wp), target :: hA(nnz_A), hC(nnz_A), alpha
    complex(wp) :: s
    type(c_ptr) :: descrA = c_null_ptr, descrB = c_null_ptr, descrC = c_null_ptr, info = c_null_ptr
    type(c_ptr) :: drp = c_null_ptr, dci = c_null_ptr, dval = c_null_ptr
    type(c_ptr) :: drpC = c_null_ptr, dciC = c_null_ptr, dvalC = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: i

    ! A = s*[[1,0,2],[0,3,0],[4,0,5]], A*A = s*s*[[9,0,12],[0,9,0],[24,0,33]]
    hrp = (/0, 2, 3, 5/)
    hci = (/0, 2, 1, 0, 2/)
    erp = (/0, 2, 3, 5/)
    eci = (/0, 2, 1, 0, 2/)
    aval = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0/)
    cval = (/9.0d0, 12.0d0, 9.0d0, 24.0d0, 33.0d0/)
    s = cmplx(1, 1, wp)
    alpha = cmplx(2, 0, wp)
    do i = 1, nnz_A
      hA(i) = s*real(aval(i), wp)
    end do

    call rocsparseCheck(rocsparse_create_mat_descr(descrA))
    call rocsparseCheck(rocsparse_create_mat_descr(descrB))
    call rocsparseCheck(rocsparse_create_mat_descr(descrC))
    call rocsparseCheck(rocsparse_create_mat_info(info))

    call hipCheck(hipMalloc(drp, (m+1)*4_c_size_t))
    call hipCheck(hipMalloc(dci, nnz_A*4_c_size_t))
    call hipCheck(hipMalloc(dval, nnz_A*es))
    call hipCheck(hipMalloc(drpC, (m+1)*4_c_size_t))
    call hipCheck(hipMemcpy(drp, c_loc(hrp(1)), (m+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dci, c_loc(hci(1)), nnz_A*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dval, c_loc(hA(1)), nnz_A*es, hipMemcpyHostToDevice))

    ! beta is null: no D term, C = alpha*A*B with B = A
    call rocsparseCheck(rocsparse_ccsrgemm_buffer_size(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, c_loc(alpha), descrA, nnz_A, drp, dci, descrB, nnz_A, drp, dci, &
         c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, info, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))

    call rocsparseCheck(rocsparse_csrgemm_nnz(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, descrA, nnz_A, drp, dci, descrB, nnz_A, drp, dci, &
         c_null_ptr, 0, c_null_ptr, c_null_ptr, descrC, drpC, c_loc(nnzC), info, dbuf))
    call checki("rocsparse_csrgemm_nnz nnz_C", 1, nnzC, nnz_A)
    call hipCheck(hipMalloc(dciC, nnz_A*4_c_size_t))
    call hipCheck(hipMalloc(dvalC, nnz_A*es))

    ! Symbolic stage: column indices of C
    call rocsparseCheck(rocsparse_csrgemm_symbolic(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, descrA, nnz_A, drp, dci, descrB, nnz_A, drp, dci, &
         c_null_ptr, 0, c_null_ptr, c_null_ptr, descrC, nnzC, drpC, dciC, info, dbuf))

    ! Numeric stage: values of C on the structure found above
    call rocsparseCheck(rocsparse_ccsrgemm_numeric(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, c_loc(alpha), descrA, nnz_A, dval, drp, dci, descrB, nnz_A, dval, drp, dci, &
         c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, c_null_ptr, &
         descrC, nnzC, dvalC, drpC, dciC, info, dbuf))
    call hipCheck(hipDeviceSynchronize())

    call hipCheck(hipMemcpy(c_loc(hrpC(1)), drpC, (m+1)*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hciC(1)), dciC, nnz_A*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hC(1)), dvalC, nnz_A*es, hipMemcpyDeviceToHost))
    do i = 1, m + 1
      call checki("rocsparse_csrgemm_nnz row_ptr_C", i, hrpC(i), erp(i))
    end do
    do i = 1, nnz_A
      call checki("rocsparse_csrgemm_symbolic col_ind_C", i, hciC(i), eci(i))
      call check("rocsparse_ccsrgemm_numeric", i, &
           real(abs(hC(i) - alpha*s*s*real(cval(i), wp)) / max(1.0_wp, abs(alpha*s*s*real(cval(i), wp))), c_double), tol)
    end do

    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(drp))
    call hipCheck(hipFree(dci))
    call hipCheck(hipFree(dval))
    call hipCheck(hipFree(drpC))
    call hipCheck(hipFree(dciC))
    call hipCheck(hipFree(dvalC))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrB))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  end subroutine run_c

  ! C = alpha*A*A through csrgemm_buffer_size, csrgemm_nnz, csrgemm_symbolic and zcsrgemm_numeric.
  subroutine run_z(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_double
    integer(c_int), parameter :: m = 3, nnz_A = 5
    integer(c_size_t), parameter :: es = 16
    real(c_double), parameter :: tol = 1.0d-10
    integer(c_int), target :: hrp(m+1), hci(nnz_A)
    integer(c_int), target :: hrpC(m+1), hciC(nnz_A), nnzC
    integer(c_int) :: erp(m+1), eci(nnz_A)
    real(c_double) :: aval(nnz_A), cval(nnz_A)
    complex(wp), target :: hA(nnz_A), hC(nnz_A), alpha
    complex(wp) :: s
    type(c_ptr) :: descrA = c_null_ptr, descrB = c_null_ptr, descrC = c_null_ptr, info = c_null_ptr
    type(c_ptr) :: drp = c_null_ptr, dci = c_null_ptr, dval = c_null_ptr
    type(c_ptr) :: drpC = c_null_ptr, dciC = c_null_ptr, dvalC = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: i

    ! A = s*[[1,0,2],[0,3,0],[4,0,5]], A*A = s*s*[[9,0,12],[0,9,0],[24,0,33]]
    hrp = (/0, 2, 3, 5/)
    hci = (/0, 2, 1, 0, 2/)
    erp = (/0, 2, 3, 5/)
    eci = (/0, 2, 1, 0, 2/)
    aval = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0/)
    cval = (/9.0d0, 12.0d0, 9.0d0, 24.0d0, 33.0d0/)
    s = cmplx(1, 1, wp)
    alpha = cmplx(2, 0, wp)
    do i = 1, nnz_A
      hA(i) = s*real(aval(i), wp)
    end do

    call rocsparseCheck(rocsparse_create_mat_descr(descrA))
    call rocsparseCheck(rocsparse_create_mat_descr(descrB))
    call rocsparseCheck(rocsparse_create_mat_descr(descrC))
    call rocsparseCheck(rocsparse_create_mat_info(info))

    call hipCheck(hipMalloc(drp, (m+1)*4_c_size_t))
    call hipCheck(hipMalloc(dci, nnz_A*4_c_size_t))
    call hipCheck(hipMalloc(dval, nnz_A*es))
    call hipCheck(hipMalloc(drpC, (m+1)*4_c_size_t))
    call hipCheck(hipMemcpy(drp, c_loc(hrp(1)), (m+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dci, c_loc(hci(1)), nnz_A*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dval, c_loc(hA(1)), nnz_A*es, hipMemcpyHostToDevice))

    ! beta is null: no D term, C = alpha*A*B with B = A
    call rocsparseCheck(rocsparse_zcsrgemm_buffer_size(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, c_loc(alpha), descrA, nnz_A, drp, dci, descrB, nnz_A, drp, dci, &
         c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, info, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))

    call rocsparseCheck(rocsparse_csrgemm_nnz(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, descrA, nnz_A, drp, dci, descrB, nnz_A, drp, dci, &
         c_null_ptr, 0, c_null_ptr, c_null_ptr, descrC, drpC, c_loc(nnzC), info, dbuf))
    call checki("rocsparse_csrgemm_nnz nnz_C", 1, nnzC, nnz_A)
    call hipCheck(hipMalloc(dciC, nnz_A*4_c_size_t))
    call hipCheck(hipMalloc(dvalC, nnz_A*es))

    ! Symbolic stage: column indices of C
    call rocsparseCheck(rocsparse_csrgemm_symbolic(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, descrA, nnz_A, drp, dci, descrB, nnz_A, drp, dci, &
         c_null_ptr, 0, c_null_ptr, c_null_ptr, descrC, nnzC, drpC, dciC, info, dbuf))

    ! Numeric stage: values of C on the structure found above
    call rocsparseCheck(rocsparse_zcsrgemm_numeric(handle, rocsparse_operation_none, rocsparse_operation_none, &
         m, m, m, c_loc(alpha), descrA, nnz_A, dval, drp, dci, descrB, nnz_A, dval, drp, dci, &
         c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, c_null_ptr, &
         descrC, nnzC, dvalC, drpC, dciC, info, dbuf))
    call hipCheck(hipDeviceSynchronize())

    call hipCheck(hipMemcpy(c_loc(hrpC(1)), drpC, (m+1)*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hciC(1)), dciC, nnz_A*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hC(1)), dvalC, nnz_A*es, hipMemcpyDeviceToHost))
    do i = 1, m + 1
      call checki("rocsparse_csrgemm_nnz row_ptr_C", i, hrpC(i), erp(i))
    end do
    do i = 1, nnz_A
      call checki("rocsparse_csrgemm_symbolic col_ind_C", i, hciC(i), eci(i))
      call check("rocsparse_zcsrgemm_numeric", i, &
           real(abs(hC(i) - alpha*s*s*real(cval(i), wp)) / max(1.0_wp, abs(alpha*s*s*real(cval(i), wp))), c_double), tol)
    end do

    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(drp))
    call hipCheck(hipFree(dci))
    call hipCheck(hipFree(dval))
    call hipCheck(hipFree(drpC))
    call hipCheck(hipFree(dciC))
    call hipCheck(hipFree(dvalC))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrB))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  end subroutine run_z

end program rocsparse_csrgemm_stages_variants
