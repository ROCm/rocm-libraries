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
! rocSPARSE bsric0 in every precision (Fortran 2003)
!
! A is a 4x4 tridiagonal positive definite matrix stored in BSR format with
! 2x2 row-major blocks, all four blocks present (mb = 2, nnzb = 4). The block
! pattern is dense, so IC(0) is the exact Cholesky factor L (A = L*L^H), and
! since A is tridiagonal the zero entries of L stay zero. Each precision runs
! buffer_size -> analysis -> bsric0, checks the lower triangle (diagonal
! included) of the in-place result against the Cholesky factor computed on the
! host, checks that rocsparse_bsric0_zero_pivot reports -1 and releases the
! analysis data with rocsparse_bsric0_clear. The strict upper triangle is not
! checked.
!
! Real matrices: 4 on the diagonal, 1 on both off-diagonals.
! Complex matrices (Hermitian): 4 on the diagonal, (1,1) above, (1,-1) below.
!!!!!!!!!!!!!!

program rocsparse_bsric0_variants
  use iso_c_binding
  use hip
  use rocsparse
  implicit none
  integer(c_int), parameter :: n = 4, mb = 2, nnzb = 4, bdim = 2, nval = 16
  integer(c_int), target :: hRowPtr(mb+1) = (/0, 2, 4/)
  integer(c_int), target :: hColInd(nnzb) = (/0, 1, 0, 1/)
  ! Values of the current run in BSR order (input) and the expected factor.
  complex(c_double_complex) :: hIn(nval), hExp(nval)
  logical :: lower(nval)
  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: dRowPtr = c_null_ptr, dColInd = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_bsric0_variants' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(dRowPtr, int(mb+1,c_size_t) * 4))
  call hipCheck(hipMalloc(dColInd, int(nnzb,c_size_t) * 4))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(mb+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnzb,c_size_t) * 4, hipMemcpyHostToDevice))
  call rocsparseCheck(rocsparse_create_handle(handle))

  call setup(.false.)
  call run_s()
  call run_d()
  call setup(.true.)
  call run_c()
  call run_z()

  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dColInd))
  write(*,*) "PASSED!"

contains

  ! Position (1-based) of A(i,j) in the BSR value array.
  integer function bidx(i, j)
    integer, intent(in) :: i, j
    bidx = (((i-1)/bdim)*mb + (j-1)/bdim) * bdim*bdim + mod(i-1,bdim)*bdim + mod(j-1,bdim) + 1
  end function bidx

  ! Fill hIn with A and hExp with its Cholesky factor L (lower part only).
  subroutine setup(cplx)
    logical, intent(in) :: cplx
    complex(c_double_complex) :: a(n,n), l(n,n), s
    integer :: i, j, k

    a = (0.0d0, 0.0d0)
    do i = 1, n
       a(i,i) = (4.0d0, 0.0d0)
       if (cplx) then
          if (i < n) a(i,i+1) = (1.0d0, 1.0d0)
          if (i > 1) a(i,i-1) = (1.0d0, -1.0d0)
       else
          if (i < n) a(i,i+1) = (1.0d0, 0.0d0)
          if (i > 1) a(i,i-1) = (1.0d0, 0.0d0)
       end if
    end do
    l = (0.0d0, 0.0d0)
    do j = 1, n
       s = a(j,j)
       do k = 1, j-1
          s = s - l(j,k)*conjg(l(j,k))
       end do
       l(j,j) = sqrt(real(s, c_double))
       do i = j+1, n
          s = a(i,j)
          do k = 1, j-1
             s = s - l(i,k)*conjg(l(j,k))
          end do
          l(i,j) = s / l(j,j)
       end do
    end do
    do j = 1, n
       do i = 1, n
          hIn(bidx(i,j)) = a(i,j)
          hExp(bidx(i,j)) = l(i,j)
          lower(bidx(i,j)) = (i >= j)
       end do
    end do
  end subroutine setup

  subroutine check_vals(hOut, tol, label)
    complex(c_double_complex), intent(in) :: hOut(nval)
    real(c_double), intent(in) :: tol
    character(*), intent(in) :: label
    integer :: i

    do i = 1, nval
       if (lower(i) .and. abs(hOut(i) - hExp(i)) > tol) then
          write(*,*) "FAILED! ", label, ": val(", i, ") = ", hOut(i), " expected ", hExp(i)
          call exit(1)
       end if
    end do
  end subroutine check_vals

  ! No zero pivot must be reported, then release the analysis data.
  subroutine finish(info, label)
    type(c_ptr), intent(in) :: info
    character(*), intent(in) :: label
    integer(c_int), target :: pos

    pos = -2
    call rocsparseCheck(rocsparse_bsric0_zero_pivot(handle, info, c_loc(pos)))
    if (pos /= -1) then
       write(*,*) "FAILED! ", label, ": zero pivot at ", pos, " expected -1"
       call exit(1)
    end if
    call rocsparseCheck(rocsparse_bsric0_clear(handle, info))
  end subroutine finish

  subroutine run_s()
    real(c_float), target :: hVal(nval)
    type(c_ptr) :: descr, info, dVal, dBuf
    integer(c_size_t), target :: bufSize

    hVal = real(hIn, c_float)
    call hipCheck(hipMalloc(dVal, int(nval,c_size_t) * 4))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nval,c_size_t) * 4, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_descr(descr))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_sbsric0_buffer_size(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_sbsric0_analysis(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    call rocsparseCheck(rocsparse_sbsric0(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nval,c_size_t) * 4, hipMemcpyDeviceToHost))
    call check_vals(cmplx(hVal, 0.0, c_double_complex), 1.0d-4, "sbsric0")
    call finish(info, "sbsric0")
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBuf))
  end subroutine run_s

  subroutine run_d()
    real(c_double), target :: hVal(nval)
    type(c_ptr) :: descr, info, dVal, dBuf
    integer(c_size_t), target :: bufSize

    hVal = real(hIn, c_double)
    call hipCheck(hipMalloc(dVal, int(nval,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nval,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_descr(descr))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_dbsric0_buffer_size(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_dbsric0_analysis(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    call rocsparseCheck(rocsparse_dbsric0(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nval,c_size_t) * 8, hipMemcpyDeviceToHost))
    call check_vals(cmplx(hVal, 0.0d0, c_double_complex), 1.0d-12, "dbsric0")
    call finish(info, "dbsric0")
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBuf))
  end subroutine run_d

  subroutine run_c()
    complex(c_float_complex), target :: hVal(nval)
    type(c_ptr) :: descr, info, dVal, dBuf
    integer(c_size_t), target :: bufSize

    hVal = cmplx(hIn, kind=c_float_complex)
    call hipCheck(hipMalloc(dVal, int(nval,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nval,c_size_t) * 8, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_descr(descr))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_cbsric0_buffer_size(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_cbsric0_analysis(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    call rocsparseCheck(rocsparse_cbsric0(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nval,c_size_t) * 8, hipMemcpyDeviceToHost))
    call check_vals(cmplx(hVal, kind=c_double_complex), 1.0d-4, "cbsric0")
    call finish(info, "cbsric0")
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBuf))
  end subroutine run_c

  subroutine run_z()
    complex(c_double_complex), target :: hVal(nval)
    type(c_ptr) :: descr, info, dVal, dBuf
    integer(c_size_t), target :: bufSize

    hVal = hIn
    call hipCheck(hipMalloc(dVal, int(nval,c_size_t) * 16))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nval,c_size_t) * 16, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_create_mat_descr(descr))
    call rocsparseCheck(rocsparse_create_mat_info(info))
    call rocsparseCheck(rocsparse_zbsric0_buffer_size(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_zbsric0_analysis(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_analysis_policy_reuse, rocsparse_solve_policy_auto, dBuf))
    call rocsparseCheck(rocsparse_zbsric0(handle, rocsparse_direction_row, mb, nnzb, descr, &
         dVal, dRowPtr, dColInd, bdim, info, rocsparse_solve_policy_auto, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hVal(1)), dVal, int(nval,c_size_t) * 16, hipMemcpyDeviceToHost))
    call check_vals(hVal, 1.0d-12, "zbsric0")
    call finish(info, "zbsric0")
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBuf))
  end subroutine run_z

end program rocsparse_bsric0_variants
