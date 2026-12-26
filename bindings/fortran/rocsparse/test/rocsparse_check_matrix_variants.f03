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
! rocSPARSE check_matrix for the CSR, COO, CSC and ELL formats (Fortran 2003)
!
! Calls the buffer size query and the check of every precision (s, d, c, z)
! on the same valid 3x3 tridiagonal matrix and checks that each query
! returns a positive size and each check reports rocsparse_data_status_success
! (data_status is always a host variable). The matrix is symmetric, so its CSC
! arrays equal its CSR arrays. dcheck_matrix_csr is covered by another test.
! Every check then runs again with one column index set to 3 (out of range),
! and must report rocsparse_data_status_invalid_index instead.
!
!   A = [ 4 1 0 ]
!       [ 1 4 1 ]
!       [ 0 1 4 ]
!
! ELL of width 3, column-major, padded with column -1 and value 0.
!!!!!!!!!!!!!!

program rocsparse_check_matrix_variants
  use iso_c_binding
  use hip
  use rocsparse
  implicit none
  integer(c_int), parameter :: m = 3, n = 3, nnz = 7, w = 3
  integer(c_int), target :: hRowPtr(4) = (/0, 2, 5, 7/)
  integer(c_int), target :: hRowInd(7) = (/0, 0, 1, 1, 1, 2, 2/)
  integer(c_int), target :: hColInd(7) = (/0, 1, 0, 1, 2, 1, 2/)
  integer(c_int), target :: hEllCol(9) = (/0, 0, 1, 1, 1, 2, -1, 2, -1/)
  integer(c_int), target :: hColBad(7) = (/0, 1, 0, 1, 2, 1, 3/)
  integer(c_int), target :: hEllColBad(9) = (/0, 0, 1, 1, 1, 3, -1, 2, -1/)
  real(c_float), target :: sVal(7), sEll(9)
  real(c_double), target :: dVal(7), dEll(9)
  complex(c_float_complex), target :: cVal(7), cEll(9)
  complex(c_double_complex), target :: zVal(7), zEll(9)
  real(c_double) :: aVal(7) = (/4.0d0, 1.0d0, 1.0d0, 4.0d0, 1.0d0, 1.0d0, 4.0d0/)
  real(c_double) :: aEll(9) = (/4.0d0, 1.0d0, 1.0d0, 1.0d0, 4.0d0, 4.0d0, 0.0d0, 1.0d0, 0.0d0/)
  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: dRowPtr, dRowInd, dColInd, dEllCol, dV, dE
  integer(c_size_t), target :: bsz
  integer(c_int), target :: dstat
  integer(c_int) :: expect
  integer(c_int), parameter :: base = rocsparse_index_base_zero, mtype = rocsparse_matrix_type_general
  integer(c_int), parameter :: uplo = rocsparse_fill_mode_lower, stor = rocsparse_storage_mode_sorted

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_check_matrix_variants' (Fortran 2003 interfaces) - "

  sVal = real(aVal, c_float)
  sEll = real(aEll, c_float)
  dVal = aVal
  dEll = aEll
  cVal = cmplx(aVal, 0.0d0, c_float_complex)
  cEll = cmplx(aEll, 0.0d0, c_float_complex)
  zVal = cmplx(aVal, 0.0d0, c_double_complex)
  zEll = cmplx(aEll, 0.0d0, c_double_complex)

  call hipCheck(hipMalloc(dRowPtr, int(4*4, c_size_t)))
  call hipCheck(hipMalloc(dRowInd, int(nnz*4, c_size_t)))
  call hipCheck(hipMalloc(dColInd, int(nnz*4, c_size_t)))
  call hipCheck(hipMalloc(dEllCol, int(9*4, c_size_t)))
  call hipCheck(hipMalloc(dV, int(nnz*16, c_size_t)))
  call hipCheck(hipMalloc(dE, int(9*16, c_size_t)))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(4*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dRowInd, c_loc(hRowInd(1)), int(nnz*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnz*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dEllCol, c_loc(hEllCol(1)), int(9*4, c_size_t), hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))

  ! Pass 1: the valid matrix must be reported as rocsparse_data_status_success.
  expect = rocsparse_data_status_success
  call run_all()

  ! Pass 2: the same matrix with one out-of-range index (column 3 of a 3x3
  ! matrix in row 2 of the CSR/COO/ELL arrays, read as row 3 by the CSC check)
  ! must be reported as rocsparse_data_status_invalid_index by every check.
  call hipCheck(hipMemcpy(dColInd, c_loc(hColBad(1)), int(nnz*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dEllCol, c_loc(hEllColBad(1)), int(9*4, c_size_t), hipMemcpyHostToDevice))
  expect = rocsparse_data_status_invalid_index
  call run_all()

  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dRowInd))
  call hipCheck(hipFree(dColInd))
  call hipCheck(hipFree(dEllCol))
  call hipCheck(hipFree(dV))
  call hipCheck(hipFree(dE))
  write(*,*) "PASSED!"

contains

  ! Runs the buffer size query and the check of every precision and format on
  ! the arrays currently on the device; run_check compares against expect.
  subroutine run_all()
  ! ---- single precision ----------------------------------------------------
  call hipCheck(hipMemcpy(dV, c_loc(sVal(1)), int(nnz*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dE, c_loc(sEll(1)), int(9*4, c_size_t), hipMemcpyHostToDevice))
  bsz = 0
  call rocsparseCheck(rocsparse_scheck_matrix_csr_buffer_size(handle, m, n, nnz, dV, dRowPtr, dColInd, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_scheck_matrix_csr", 1)
  bsz = 0
  call rocsparseCheck(rocsparse_scheck_matrix_coo_buffer_size(handle, m, n, nnz, dV, dRowInd, dColInd, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_scheck_matrix_coo", 2)
  bsz = 0
  call rocsparseCheck(rocsparse_scheck_matrix_csc_buffer_size(handle, m, n, nnz, dV, dRowPtr, dColInd, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_scheck_matrix_csc", 3)
  bsz = 0
  call rocsparseCheck(rocsparse_scheck_matrix_ell_buffer_size(handle, m, n, w, dE, dEllCol, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_scheck_matrix_ell", 4)

  ! ---- double precision (dcheck_matrix_csr has its own test) ---------------
  call hipCheck(hipMemcpy(dV, c_loc(dVal(1)), int(nnz*8, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dE, c_loc(dEll(1)), int(9*8, c_size_t), hipMemcpyHostToDevice))
  bsz = 0
  call rocsparseCheck(rocsparse_dcheck_matrix_coo_buffer_size(handle, m, n, nnz, dV, dRowInd, dColInd, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_dcheck_matrix_coo", 6)
  bsz = 0
  call rocsparseCheck(rocsparse_dcheck_matrix_csc_buffer_size(handle, m, n, nnz, dV, dRowPtr, dColInd, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_dcheck_matrix_csc", 7)
  bsz = 0
  call rocsparseCheck(rocsparse_dcheck_matrix_ell_buffer_size(handle, m, n, w, dE, dEllCol, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_dcheck_matrix_ell", 8)

  ! ---- single complex ------------------------------------------------------
  call hipCheck(hipMemcpy(dV, c_loc(cVal(1)), int(nnz*8, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dE, c_loc(cEll(1)), int(9*8, c_size_t), hipMemcpyHostToDevice))
  bsz = 0
  call rocsparseCheck(rocsparse_ccheck_matrix_csr_buffer_size(handle, m, n, nnz, dV, dRowPtr, dColInd, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_ccheck_matrix_csr", 9)
  bsz = 0
  call rocsparseCheck(rocsparse_ccheck_matrix_coo_buffer_size(handle, m, n, nnz, dV, dRowInd, dColInd, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_ccheck_matrix_coo", 10)
  bsz = 0
  call rocsparseCheck(rocsparse_ccheck_matrix_csc_buffer_size(handle, m, n, nnz, dV, dRowPtr, dColInd, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_ccheck_matrix_csc", 11)
  bsz = 0
  call rocsparseCheck(rocsparse_ccheck_matrix_ell_buffer_size(handle, m, n, w, dE, dEllCol, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_ccheck_matrix_ell", 12)

  ! ---- double complex ------------------------------------------------------
  call hipCheck(hipMemcpy(dV, c_loc(zVal(1)), int(nnz*16, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dE, c_loc(zEll(1)), int(9*16, c_size_t), hipMemcpyHostToDevice))
  bsz = 0
  call rocsparseCheck(rocsparse_zcheck_matrix_csr_buffer_size(handle, m, n, nnz, dV, dRowPtr, dColInd, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_zcheck_matrix_csr", 13)
  bsz = 0
  call rocsparseCheck(rocsparse_zcheck_matrix_coo_buffer_size(handle, m, n, nnz, dV, dRowInd, dColInd, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_zcheck_matrix_coo", 14)
  bsz = 0
  call rocsparseCheck(rocsparse_zcheck_matrix_csc_buffer_size(handle, m, n, nnz, dV, dRowPtr, dColInd, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_zcheck_matrix_csc", 15)
  bsz = 0
  call rocsparseCheck(rocsparse_zcheck_matrix_ell_buffer_size(handle, m, n, w, dE, dEllCol, &
       base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_zcheck_matrix_ell", 16)
  end subroutine run_all

  ! Checks the size from the buffer size query, allocates the workspace, runs
  ! the check selected by which and checks the data status.
  subroutine run_check(what, which)
    character(*), intent(in) :: what
    integer, intent(in) :: which
    type(c_ptr) :: dBuf

    if (bsz <= 0) then
      write(*,*) "FAILED! ", what, "_buffer_size returned ", bsz
      call exit(1)
    end if
    call hipCheck(hipMalloc(dBuf, bsz))
    dstat = -1
    select case (which)
    case (1)
      call rocsparseCheck(rocsparse_scheck_matrix_csr(handle, m, n, nnz, dV, dRowPtr, dColInd, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (2)
      call rocsparseCheck(rocsparse_scheck_matrix_coo(handle, m, n, nnz, dV, dRowInd, dColInd, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (3)
      call rocsparseCheck(rocsparse_scheck_matrix_csc(handle, m, n, nnz, dV, dRowPtr, dColInd, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (4)
      call rocsparseCheck(rocsparse_scheck_matrix_ell(handle, m, n, w, dE, dEllCol, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (6)
      call rocsparseCheck(rocsparse_dcheck_matrix_coo(handle, m, n, nnz, dV, dRowInd, dColInd, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (7)
      call rocsparseCheck(rocsparse_dcheck_matrix_csc(handle, m, n, nnz, dV, dRowPtr, dColInd, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (8)
      call rocsparseCheck(rocsparse_dcheck_matrix_ell(handle, m, n, w, dE, dEllCol, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (9)
      call rocsparseCheck(rocsparse_ccheck_matrix_csr(handle, m, n, nnz, dV, dRowPtr, dColInd, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (10)
      call rocsparseCheck(rocsparse_ccheck_matrix_coo(handle, m, n, nnz, dV, dRowInd, dColInd, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (11)
      call rocsparseCheck(rocsparse_ccheck_matrix_csc(handle, m, n, nnz, dV, dRowPtr, dColInd, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (12)
      call rocsparseCheck(rocsparse_ccheck_matrix_ell(handle, m, n, w, dE, dEllCol, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (13)
      call rocsparseCheck(rocsparse_zcheck_matrix_csr(handle, m, n, nnz, dV, dRowPtr, dColInd, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (14)
      call rocsparseCheck(rocsparse_zcheck_matrix_coo(handle, m, n, nnz, dV, dRowInd, dColInd, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (15)
      call rocsparseCheck(rocsparse_zcheck_matrix_csc(handle, m, n, nnz, dV, dRowPtr, dColInd, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (16)
      call rocsparseCheck(rocsparse_zcheck_matrix_ell(handle, m, n, w, dE, dEllCol, &
           base, mtype, uplo, stor, c_loc(dstat), dBuf))
    end select
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipFree(dBuf))
    if (dstat /= expect) then
      write(*,*) "FAILED! ", what, " data status ", dstat, " expected ", expect
      call exit(1)
    end if
  end subroutine run_check

end program rocsparse_check_matrix_variants
