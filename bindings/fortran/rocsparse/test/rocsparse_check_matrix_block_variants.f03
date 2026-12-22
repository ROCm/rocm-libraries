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
! rocSPARSE check_matrix for the GEBSR, GEBSC and HYB formats (Fortran 2003)
!
! Calls the buffer size query and the check of every precision (s, d, c, z)
! for GEBSR and GEBSC, and the precision-free HYB check, on valid matrices,
! and checks that each query returns a positive size and each check reports
! rocsparse_data_status_success (data_status is a host variable). The GEBSR
! and GEBSC checks then run again with one block index out of range and must
! report rocsparse_data_status_invalid_index.
!
! GEBSR/GEBSC: a 4x6 matrix of 2x3 blocks, 2 block rows and 2 block columns,
! with blocks (0,0), (0,1) and (1,1), all entries one:
!   GEBSR row_ptr = 0 2 3, col_ind = 0 1 1
!   GEBSC col_ptr = 0 1 3, row_ind = 0 0 1
! HYB: the 3x3 tridiagonal matrix [4 1 0; 1 4 1; 0 1 4] converted from CSR
! by rocsparse_dcsr2hyb with automatic partitioning.
!!!!!!!!!!!!!!

program rocsparse_check_matrix_block_variants
  use iso_c_binding
  use hip
  use rocsparse
  implicit none
  integer(c_int), parameter :: mb = 2, nb = 2, nnzb = 3, rbd = 2, cbd = 3, nv = nnzb*rbd*cbd
  integer(c_int), parameter :: m = 3, nnz = 7
  integer(c_int), target :: hBsrPtr(3) = (/0, 2, 3/)
  integer(c_int), target :: hBsrInd(3) = (/0, 1, 1/)
  integer(c_int), target :: hBscPtr(3) = (/0, 1, 3/)
  integer(c_int), target :: hBscInd(3) = (/0, 0, 1/)
  integer(c_int), target :: hBsrIndBad(3) = (/0, 1, 2/)
  integer(c_int), target :: hBscIndBad(3) = (/0, 0, 2/)
  integer(c_int), target :: hRowPtr(4) = (/0, 2, 5, 7/)
  integer(c_int), target :: hColInd(7) = (/0, 1, 0, 1, 2, 1, 2/)
  real(c_double), target :: hCsrVal(7) = (/4.0d0, 1.0d0, 1.0d0, 4.0d0, 1.0d0, 1.0d0, 4.0d0/)
  real(c_float), target :: sVal(nv)
  real(c_double), target :: dVal(nv)
  complex(c_float_complex), target :: cVal(nv)
  complex(c_double_complex), target :: zVal(nv)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr, hyb = c_null_ptr
  type(c_ptr) :: dBsrPtr, dBsrInd, dBscPtr, dBscInd, dV, dRowPtr, dColInd, dCsrVal
  integer(c_size_t), target :: bsz
  integer(c_int), target :: dstat
  integer(c_int) :: expect
  integer(c_int), parameter :: dir = rocsparse_direction_row
  integer(c_int), parameter :: base = rocsparse_index_base_zero, mtype = rocsparse_matrix_type_general
  integer(c_int), parameter :: uplo = rocsparse_fill_mode_lower, stor = rocsparse_storage_mode_sorted

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_check_matrix_block_variants' (Fortran 2003 interfaces) - "

  sVal = 1.0
  dVal = 1.0d0
  cVal = (1.0, 0.0)
  zVal = (1.0d0, 0.0d0)

  call hipCheck(hipMalloc(dBsrPtr, int(3*4, c_size_t)))
  call hipCheck(hipMalloc(dBsrInd, int(3*4, c_size_t)))
  call hipCheck(hipMalloc(dBscPtr, int(3*4, c_size_t)))
  call hipCheck(hipMalloc(dBscInd, int(3*4, c_size_t)))
  call hipCheck(hipMalloc(dV, int(nv*16, c_size_t)))
  call hipCheck(hipMalloc(dRowPtr, int(4*4, c_size_t)))
  call hipCheck(hipMalloc(dColInd, int(nnz*4, c_size_t)))
  call hipCheck(hipMalloc(dCsrVal, int(nnz*8, c_size_t)))
  call hipCheck(hipMemcpy(dBsrPtr, c_loc(hBsrPtr(1)), int(3*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dBsrInd, c_loc(hBsrInd(1)), int(3*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dBscPtr, c_loc(hBscPtr(1)), int(3*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dBscInd, c_loc(hBscInd(1)), int(3*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(4*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnz*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dCsrVal, c_loc(hCsrVal(1)), int(nnz*8, c_size_t), hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))

  ! Pass 1: the valid GEBSR/GEBSC matrices must be reported as success.
  expect = rocsparse_data_status_success
  call run_all()

  ! Pass 2: one out-of-range block index (block column 2 in the GEBSR arrays,
  ! block row 2 in the GEBSC arrays, with mb = nb = 2) must be reported as
  ! rocsparse_data_status_invalid_index by every GEBSR/GEBSC check.
  call hipCheck(hipMemcpy(dBsrInd, c_loc(hBsrIndBad(1)), int(3*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dBscInd, c_loc(hBscIndBad(1)), int(3*4, c_size_t), hipMemcpyHostToDevice))
  expect = rocsparse_data_status_invalid_index
  call run_all()

  ! The HYB check only runs on the valid matrix: csr2hyb cannot build an invalid one.
  expect = rocsparse_data_status_success

  ! ---- HYB, filled from the tridiagonal CSR matrix -------------------------
  call rocsparseCheck(rocsparse_create_mat_descr(descr))
  call rocsparseCheck(rocsparse_create_hyb_mat(hyb))
  call rocsparseCheck(rocsparse_dcsr2hyb(handle, m, m, descr, dCsrVal, dRowPtr, dColInd, hyb, &
       0, rocsparse_hyb_partition_auto))
  call hipCheck(hipDeviceSynchronize())
  bsz = 0
  call rocsparseCheck(rocsparse_check_matrix_hyb_buffer_size(handle, hyb, base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_check_matrix_hyb", 9)

  call rocsparseCheck(rocsparse_destroy_hyb_mat(hyb))
  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dBsrPtr))
  call hipCheck(hipFree(dBsrInd))
  call hipCheck(hipFree(dBscPtr))
  call hipCheck(hipFree(dBscInd))
  call hipCheck(hipFree(dV))
  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dColInd))
  call hipCheck(hipFree(dCsrVal))
  write(*,*) "PASSED!"

contains

  ! Runs the GEBSR and GEBSC buffer size queries and checks of every precision
  ! on the arrays currently on the device; run_check compares against expect.
  subroutine run_all()
  ! ---- single precision ----------------------------------------------------
  call hipCheck(hipMemcpy(dV, c_loc(sVal(1)), int(nv*4, c_size_t), hipMemcpyHostToDevice))
  bsz = 0
  call rocsparseCheck(rocsparse_scheck_matrix_gebsr_buffer_size(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
       dBsrPtr, dBsrInd, base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_scheck_matrix_gebsr", 1)
  bsz = 0
  call rocsparseCheck(rocsparse_scheck_matrix_gebsc_buffer_size(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
       dBscPtr, dBscInd, base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_scheck_matrix_gebsc", 2)

  ! ---- double precision ----------------------------------------------------
  call hipCheck(hipMemcpy(dV, c_loc(dVal(1)), int(nv*8, c_size_t), hipMemcpyHostToDevice))
  bsz = 0
  call rocsparseCheck(rocsparse_dcheck_matrix_gebsr_buffer_size(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
       dBsrPtr, dBsrInd, base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_dcheck_matrix_gebsr", 3)
  bsz = 0
  call rocsparseCheck(rocsparse_dcheck_matrix_gebsc_buffer_size(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
       dBscPtr, dBscInd, base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_dcheck_matrix_gebsc", 4)

  ! ---- single complex ------------------------------------------------------
  call hipCheck(hipMemcpy(dV, c_loc(cVal(1)), int(nv*8, c_size_t), hipMemcpyHostToDevice))
  bsz = 0
  call rocsparseCheck(rocsparse_ccheck_matrix_gebsr_buffer_size(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
       dBsrPtr, dBsrInd, base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_ccheck_matrix_gebsr", 5)
  bsz = 0
  call rocsparseCheck(rocsparse_ccheck_matrix_gebsc_buffer_size(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
       dBscPtr, dBscInd, base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_ccheck_matrix_gebsc", 6)

  ! ---- double complex ------------------------------------------------------
  call hipCheck(hipMemcpy(dV, c_loc(zVal(1)), int(nv*16, c_size_t), hipMemcpyHostToDevice))
  bsz = 0
  call rocsparseCheck(rocsparse_zcheck_matrix_gebsr_buffer_size(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
       dBsrPtr, dBsrInd, base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_zcheck_matrix_gebsr", 7)
  bsz = 0
  call rocsparseCheck(rocsparse_zcheck_matrix_gebsc_buffer_size(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
       dBscPtr, dBscInd, base, mtype, uplo, stor, c_loc(bsz)))
  call run_check("rocsparse_zcheck_matrix_gebsc", 8)
  end subroutine run_all

  ! Checks the size from the buffer size query, allocates the workspace, runs
  ! the check selected by which and checks the data status.
  subroutine run_check(what, which)
    character(*), intent(in) :: what
    integer, intent(in) :: which
    type(c_ptr) :: dBuf

    ! The HYB size may be zero, the others hold at least the status word.
    if (bsz <= 0 .and. which /= 9) then
      write(*,*) "FAILED! ", what, "_buffer_size returned ", bsz
      call exit(1)
    end if
    call hipCheck(hipMalloc(dBuf, max(bsz, 1_c_size_t)))
    dstat = -1
    select case (which)
    case (1)
      call rocsparseCheck(rocsparse_scheck_matrix_gebsr(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
           dBsrPtr, dBsrInd, base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (2)
      call rocsparseCheck(rocsparse_scheck_matrix_gebsc(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
           dBscPtr, dBscInd, base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (3)
      call rocsparseCheck(rocsparse_dcheck_matrix_gebsr(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
           dBsrPtr, dBsrInd, base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (4)
      call rocsparseCheck(rocsparse_dcheck_matrix_gebsc(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
           dBscPtr, dBscInd, base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (5)
      call rocsparseCheck(rocsparse_ccheck_matrix_gebsr(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
           dBsrPtr, dBsrInd, base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (6)
      call rocsparseCheck(rocsparse_ccheck_matrix_gebsc(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
           dBscPtr, dBscInd, base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (7)
      call rocsparseCheck(rocsparse_zcheck_matrix_gebsr(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
           dBsrPtr, dBsrInd, base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (8)
      call rocsparseCheck(rocsparse_zcheck_matrix_gebsc(handle, dir, mb, nb, nnzb, rbd, cbd, dV, &
           dBscPtr, dBscInd, base, mtype, uplo, stor, c_loc(dstat), dBuf))
    case (9)
      call rocsparseCheck(rocsparse_check_matrix_hyb(handle, hyb, base, mtype, uplo, stor, c_loc(dstat), dBuf))
    end select
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipFree(dBuf))
    if (dstat /= expect) then
      write(*,*) "FAILED! ", what, " data status ", dstat, " expected ", expect
      call exit(1)
    end if
  end subroutine run_check

end program rocsparse_check_matrix_block_variants
