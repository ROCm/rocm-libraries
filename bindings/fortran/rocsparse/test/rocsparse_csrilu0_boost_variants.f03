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
! rocSPARSE csrilu0 numeric boost in the remaining precisions (Fortran 2003)
!
! Calls rocsparse_{s,c,z}csrilu0_numeric_boost and the mixed precision
! rocsparse_dscsrilu0_numeric_boost (double tolerance, float value, used with
! scsrilu0) and rocsparse_dccsrilu0_numeric_boost (double tolerance, float
! complex value, used with ccsrilu0), all with the boost enabled, on a 3x3
! tridiagonal matrix whose first pivot is zero:
!
!   real:    A = [ 0 1 0 ; 1 4 1 ; 0 1 4 ]
!   complex: A = [ 0 a 0 ; b d a ; 0 b d ],  d = (4,1), a = (1,-1), b = (2,1)
!
! The zero pivot is replaced by boost_val = 2, so the in-place factors are the
! exact LU of A with A(1,1) = 2 (no fill-in for a tridiagonal matrix); they are
! checked against the LU computed on the host. Each run goes through
! buffer_size -> analysis -> numeric_boost -> csrilu0.
!!!!!!!!!!!!!!

program rocsparse_csrilu0_boost_variants
  use iso_c_binding
  use hip
  use rocsparse
  implicit none
  integer(c_int), parameter :: m = 3, nnz = 7
  integer(c_int), target :: hRowPtr(m+1) = (/0, 2, 5, 7/)
  integer(c_int), target :: hColInd(nnz) = (/0, 1, 0, 1, 2, 1, 2/)
  real(c_float), target :: tol_s = 1.0e-4, val_s = 2.0
  real(c_double), target :: tol_d = 1.0d-8
  complex(c_float_complex), target :: val_c = (2.0, 0.0)
  complex(c_double_complex), target :: val_z = (2.0d0, 0.0d0)
  complex(c_double_complex) :: hIn(nnz), hExp(nnz)
  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: dRowPtr = c_null_ptr, dColInd = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_csrilu0_boost_variants' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(dRowPtr, int(m+1,c_size_t) * 4))
  call hipCheck(hipMalloc(dColInd, int(nnz,c_size_t) * 4))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(m+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
  call rocsparseCheck(rocsparse_create_handle(handle))

  call setup((4.0d0, 0.0d0), (1.0d0, 0.0d0), (1.0d0, 0.0d0))
  call run_s(.false.)
  call run_s(.true.)
  call setup((4.0d0, 1.0d0), (1.0d0, -1.0d0), (2.0d0, 1.0d0))
  call run_c(.false.)
  call run_c(.true.)
  call run_z()

  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dColInd))
  write(*,*) "PASSED!"

contains

  ! hIn = A in CSR order with A(1,1) = 0, hExp = LU of A with A(1,1) = 2.
  subroutine setup(d, a, b)
    complex(c_double_complex), intent(in) :: d, a, b

    hIn = (/(0.0d0, 0.0d0), a, b, d, a, b, d/)
    hExp(1) = (2.0d0, 0.0d0)
    hExp(2) = a
    hExp(3) = b / hExp(1)
    hExp(4) = d - hExp(3)*hExp(2)
    hExp(5) = a
    hExp(6) = b / hExp(4)
    hExp(7) = d - hExp(6)*hExp(5)
  end subroutine setup

  subroutine check_vals(hOut, tol, label)
    complex(c_double_complex), intent(in) :: hOut(nnz)
    real(c_double), intent(in) :: tol
    character(*), intent(in) :: label
    integer :: i

    do i = 1, nnz
       if (abs(hOut(i) - hExp(i)) > tol) then
          write(*,*) "FAILED! ", label, ": val(", i, ") = ", hOut(i), " expected ", hExp(i)
          call exit(1)
       end if
    end do
  end subroutine check_vals

  ! mixed = .true. uses dscsrilu0_numeric_boost, otherwise scsrilu0_numeric_boost.
  subroutine run_s(mixed)
    logical, intent(in) :: mixed
    real(c_float), target :: hVal(nnz)
    type(c_ptr) :: descr, info, dVal, dBuf
    integer(c_size_t), target :: bufSize

    hVal = real(hIn, c_float)
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 4))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_descr(descr))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_scsrilu0_buffer_size(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
         info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_scsrilu0_analysis(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
         info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    if (mixed) then
       call rocsparseCheck(rocsparse_dscsrilu0_numeric_boost(handle, info, 1, c_loc(tol_d), c_loc(val_s)))
    else
       call rocsparseCheck(rocsparse_scsrilu0_numeric_boost(handle, info, 1, c_loc(tol_s), c_loc(val_s)))
    end if
    call rocsparseCheck(rocsparse_scsrilu0(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
         info, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nnz,c_size_t) * 4, hipMemcpyDeviceToHost))
    if (mixed) then
       call check_vals(cmplx(hVal, 0.0, c_double_complex), 1.0d-4, "dscsrilu0_numeric_boost")
    else
       call check_vals(cmplx(hVal, 0.0, c_double_complex), 1.0d-4, "scsrilu0_numeric_boost")
    end if
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBuf))
  end subroutine run_s

  ! mixed = .true. uses dccsrilu0_numeric_boost, otherwise ccsrilu0_numeric_boost.
  subroutine run_c(mixed)
    logical, intent(in) :: mixed
    complex(c_float_complex), target :: hVal(nnz)
    type(c_ptr) :: descr, info, dVal, dBuf
    integer(c_size_t), target :: bufSize

    hVal = cmplx(hIn, kind=c_float_complex)
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_descr(descr))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_ccsrilu0_buffer_size(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
         info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_ccsrilu0_analysis(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
         info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    if (mixed) then
       call rocsparseCheck(rocsparse_dccsrilu0_numeric_boost(handle, info, 1, c_loc(tol_d), c_loc(val_c)))
    else
       call rocsparseCheck(rocsparse_ccsrilu0_numeric_boost(handle, info, 1, c_loc(tol_s), c_loc(val_c)))
    end if
    call rocsparseCheck(rocsparse_ccsrilu0(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
         info, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nnz,c_size_t) * 8, hipMemcpyDeviceToHost))
    if (mixed) then
       call check_vals(cmplx(hVal, kind=c_double_complex), 1.0d-4, "dccsrilu0_numeric_boost")
    else
       call check_vals(cmplx(hVal, kind=c_double_complex), 1.0d-4, "ccsrilu0_numeric_boost")
    end if
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBuf))
  end subroutine run_c

  subroutine run_z()
    complex(c_double_complex), target :: hVal(nnz)
    type(c_ptr) :: descr, info, dVal, dBuf
    integer(c_size_t), target :: bufSize

    hVal = hIn
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 16))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_descr(descr))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_zcsrilu0_buffer_size(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
         info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_zcsrilu0_analysis(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
         info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    call rocsparseCheck(rocsparse_zcsrilu0_numeric_boost(handle, info, 1, c_loc(tol_d), c_loc(val_z)))
    call rocsparseCheck(rocsparse_zcsrilu0(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
         info, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nnz,c_size_t) * 16, hipMemcpyDeviceToHost))
    call check_vals(hVal, 1.0d-12, "zcsrilu0_numeric_boost")
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBuf))
  end subroutine run_z

end program rocsparse_csrilu0_boost_variants
