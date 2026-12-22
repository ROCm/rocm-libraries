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
! rocSPARSE csrilu0 and csric0 auxiliary routines (Fortran 2003)
!
! Factors the SPD tridiagonal matrix
!
!   A = [ 4 1 0 ]
!       [ 1 4 1 ]
!       [ 0 1 4 ]
!
! with dcsrilu0 and with dcsric0 (no fill-in, so the results are the exact LU
! and Cholesky factors, checked on the host) and around each factorization:
!   - rocsparse_csrilu0_set_tolerance / rocsparse_csric0_set_tolerance set the
!     near-singular pivot tolerance to 4.5 after the analysis, and the matching
!     get_tolerance must return 4.5;
!   - rocsparse_csrilu0_zero_pivot / rocsparse_csric0_zero_pivot report -1
!     (no exact zero pivot);
!   - rocsparse_csrilu0_singular_pivot / rocsparse_csric0_singular_pivot
!     report 0: the first pivot (4 for ILU, 2 or 4 for IC depending on whether
!     the factor or its square is compared) is below the tolerance. A
!     near-singular pivot is only recorded, the factors are still computed;
!   - rocsparse_csrilu0_clear / rocsparse_csric0_clear release the analysis.
!!!!!!!!!!!!!!

program rocsparse_csric0_csrilu0_aux_test
  use iso_c_binding
  use hip
  use rocsparse
  implicit none
  integer(c_int), parameter :: m = 3, nnz = 7
  integer(c_int), target :: hRowPtr(m+1) = (/0, 2, 5, 7/)
  integer(c_int), target :: hColInd(nnz) = (/0, 1, 0, 1, 2, 1, 2/)
  real(c_double), parameter :: hA(nnz) = (/4.0d0, 1.0d0, 1.0d0, 4.0d0, 1.0d0, 1.0d0, 4.0d0/)
  real(c_double), parameter :: stol = 4.5d0
  real(c_double), target :: hVal(nnz), tol
  real(c_double) :: hExp(nnz)
  logical :: checked(nnz)
  integer(c_int), target :: pos
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr, info = c_null_ptr
  type(c_ptr) :: dRowPtr = c_null_ptr, dColInd = c_null_ptr, dVal = c_null_ptr, dBuf = c_null_ptr
  integer(c_size_t), target :: bufSize
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_csric0_csrilu0_aux_test' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(dRowPtr, int(m+1,c_size_t) * 4))
  call hipCheck(hipMalloc(dColInd, int(nnz,c_size_t) * 4))
  call hipCheck(hipMalloc(dVal,    int(nnz,c_size_t) * 8))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(m+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(descr))

  ! ILU(0): exact LU, unit lower L and U packed.
  hExp(1) = 4.0d0
  hExp(2) = 1.0d0
  hExp(3) = 1.0d0/4.0d0
  hExp(4) = 4.0d0 - hExp(3)
  hExp(5) = 1.0d0
  hExp(6) = 1.0d0/hExp(4)
  hExp(7) = 4.0d0 - hExp(6)
  checked = .true.

  hVal = hA
  call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 8, hipMemcpyHostToDevice))
  call rocsparseCheck(rocsparse_create_mat_info(info))
  call rocsparseCheck(rocsparse_dcsrilu0_buffer_size(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
       info, c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call rocsparseCheck(rocsparse_dcsrilu0_analysis(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
       info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
  call rocsparseCheck(rocsparse_csrilu0_set_tolerance(handle, info, stol))
  tol = -1.0d0
  call rocsparseCheck(rocsparse_csrilu0_get_tolerance(handle, info, c_loc(tol)))
  if (tol /= stol) then
     write(*,*) "FAILED! csrilu0_get_tolerance = ", tol, " expected ", stol
     call exit(1)
  end if
  call rocsparseCheck(rocsparse_dcsrilu0(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
       info, rocsparse_solve_policy_auto, dBuf))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nnz,c_size_t) * 8, hipMemcpyDeviceToHost))
  call check_vals("csrilu0")
  pos = -2
  call rocsparseCheck(rocsparse_csrilu0_zero_pivot(handle, info, c_loc(pos)))
  call check_pos(-1, "csrilu0_zero_pivot")
  pos = -2
  call rocsparseCheck(rocsparse_csrilu0_singular_pivot(handle, info, c_loc(pos)))
  call check_pos(0, "csrilu0_singular_pivot")
  call rocsparseCheck(rocsparse_csrilu0_clear(handle, info))
  call rocsparseCheck(rocsparse_destroy_mat_info(info))
  call hipCheck(hipFree(dBuf))

  ! IC(0): exact Cholesky factor L in the lower triangle, upper part not checked.
  hExp(1) = 2.0d0
  hExp(3) = 1.0d0/hExp(1)
  hExp(4) = sqrt(4.0d0 - hExp(3)**2)
  hExp(6) = 1.0d0/hExp(4)
  hExp(7) = sqrt(4.0d0 - hExp(6)**2)
  checked = (/.true., .false., .true., .true., .false., .true., .true./)

  hVal = hA
  call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 8, hipMemcpyHostToDevice))
  call rocsparseCheck(rocsparse_create_mat_info(info))
  call rocsparseCheck(rocsparse_dcsric0_buffer_size(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
       info, c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call rocsparseCheck(rocsparse_dcsric0_analysis(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
       info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
  call rocsparseCheck(rocsparse_csric0_set_tolerance(handle, info, stol))
  tol = -1.0d0
  call rocsparseCheck(rocsparse_csric0_get_tolerance(handle, info, c_loc(tol)))
  if (tol /= stol) then
     write(*,*) "FAILED! csric0_get_tolerance = ", tol, " expected ", stol
     call exit(1)
  end if
  call rocsparseCheck(rocsparse_dcsric0(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
       info, rocsparse_solve_policy_auto, dBuf))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nnz,c_size_t) * 8, hipMemcpyDeviceToHost))
  call check_vals("csric0")
  pos = -2
  call rocsparseCheck(rocsparse_csric0_zero_pivot(handle, info, c_loc(pos)))
  call check_pos(-1, "csric0_zero_pivot")
  pos = -2
  call rocsparseCheck(rocsparse_csric0_singular_pivot(handle, info, c_loc(pos)))
  call check_pos(0, "csric0_singular_pivot")
  call rocsparseCheck(rocsparse_csric0_clear(handle, info))
  call rocsparseCheck(rocsparse_destroy_mat_info(info))
  call hipCheck(hipFree(dBuf))

  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dColInd))
  call hipCheck(hipFree(dVal))
  write(*,*) "PASSED!"

contains

  subroutine check_vals(label)
    character(*), intent(in) :: label

    do i = 1, nnz
       if (checked(i) .and. abs(hVal(i) - hExp(i)) > 1.0d-12) then
          write(*,*) "FAILED! ", label, ": val(", i, ") = ", hVal(i), " expected ", hExp(i)
          call exit(1)
       end if
    end do
  end subroutine check_vals

  subroutine check_pos(expected, label)
    integer, intent(in) :: expected
    character(*), intent(in) :: label

    if (pos /= expected) then
       write(*,*) "FAILED! ", label, " = ", pos, " expected ", expected
       call exit(1)
    end if
  end subroutine check_pos

end program rocsparse_csric0_csrilu0_aux_test
