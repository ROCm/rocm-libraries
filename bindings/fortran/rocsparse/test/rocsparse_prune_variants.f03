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
! rocSPARSE pruning, single and double precision (Fortran 2003)
!
! Works on the 3x3 matrix (column-major dense, or the same matrix in CSR)
!
!   A = [ 1  0 -6 ]
!       [ 0 -3  0 ]
!       [ 8  0  5 ]
!
! Threshold 2.5 (host pointer): Xprune_dense2csr and Xprune_csr2csr, after their
! buffer_size and nnz steps, must keep exactly -6, -3, 8, 5, giving row_ptr
! (0,1,2,4) and col_ind (2,1,0,2). By percentage: the _by_percentage forms
! (40 percent of the CSR entries, 50 percent of the dense entries) must return
! a CSR matrix whose every entry is the matching entry of A, holding the
! largest-magnitude entries only (each kept entry larger than each dropped
! one), and a count consistent with the percentage (2 to 4 kept entries).
!!!!!!!!!!!!!!

program rocsparse_prune_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 3, n = 3, lda = 3, nnzA = 5, nnzExp = 4
  integer(c_int), target :: hRowA(4) = (/0, 2, 3, 5/), hColA(5) = (/0, 2, 1, 0, 2/)
  integer(c_int), parameter :: expRow(4) = (/0, 1, 2, 4/), expCol(4) = (/2, 1, 0, 2/)
  real(c_double), parameter :: denseA(9) = (/1.0d0, 0.0d0, 8.0d0, 0.0d0, -3.0d0, 0.0d0, -6.0d0, 0.0d0, 5.0d0/)
  real(c_double), parameter :: csrA(5) = (/1.0d0, -6.0d0, -3.0d0, 8.0d0, 5.0d0/)
  real(c_double), parameter :: expVal(4) = (/-6.0d0, -3.0d0, 8.0d0, 5.0d0/)
  type(c_ptr) :: handle = c_null_ptr, descrA = c_null_ptr, descrC = c_null_ptr, info = c_null_ptr
  type(c_ptr) :: dRowA = c_null_ptr, dColA = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_prune_variants' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(dRowA, int((m+1)*4, c_size_t)))
  call hipCheck(hipMalloc(dColA, int(nnzA*4, c_size_t)))
  call hipCheck(hipMemcpy(dRowA, c_loc(hRowA(1)), int((m+1)*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dColA, c_loc(hColA(1)), int(nnzA*4, c_size_t), hipMemcpyHostToDevice))
  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(descrA))
  call rocsparseCheck(rocsparse_create_mat_descr(descrC))
  call rocsparseCheck(rocsparse_create_mat_info(info))

  call run_s()
  call run_d()

  call rocsparseCheck(rocsparse_destroy_mat_info(info))
  call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
  call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dColA))
  call hipCheck(hipFree(dRowA))

  write(*,*) "PASSED!"

contains

  ! Exact threshold result: row_ptr, col_ind and values against the expected ones.
  subroutine check_exact(what, nnzC, row, col, val)
    character(*), intent(in) :: what
    integer(c_int), intent(in) :: nnzC, row(4), col(4)
    real(c_double), intent(in) :: val(4)
    integer :: i

    if (nnzC /= nnzExp) then
      write(*,*) "FAILED! ", what, ": nnz ", nnzC, " expected ", nnzExp
      call exit(1)
    end if
    do i = 1, 4
      if (row(i) /= expRow(i) .or. col(i) /= expCol(i) .or. abs(val(i) - expVal(i)) > 1.0d-6) then
        write(*,*) "FAILED! ", what, ": wrong entry at ", i
        call exit(1)
      end if
    end do
  end subroutine check_exact

  ! Percentage result: a valid CSR made of entries of A, the largest in magnitude.
  subroutine check_percentage(what, nnzC, row, col, val)
    character(*), intent(in) :: what
    integer(c_int), intent(in) :: nnzC, row(4), col(:)
    real(c_double), intent(in) :: val(:)
    real(c_double) :: dense(9), minKept, maxDropped
    integer :: i, k

    if (nnzC < 2 .or. nnzC > 4 .or. row(1) /= 0 .or. row(4) /= nnzC) then
      write(*,*) "FAILED! ", what, ": nnz ", nnzC, " row_ptr ", row
      call exit(1)
    end if
    dense = 0.0d0
    do i = 1, 3
      if (row(i+1) < row(i)) then
        write(*,*) "FAILED! ", what, ": row_ptr not monotone"
        call exit(1)
      end if
      do k = row(i) + 1, row(i+1)
        if (col(k) < 0 .or. col(k) > 2) then
          write(*,*) "FAILED! ", what, ": bad column ", col(k)
          call exit(1)
        end if
        dense(i + 3*col(k)) = val(k)
      end do
    end do
    minKept = huge(1.0d0)
    maxDropped = 0.0d0
    do i = 1, 9
      if (dense(i) /= 0.0d0) then
        if (abs(dense(i) - denseA(i)) > 1.0d-6) then
          write(*,*) "FAILED! ", what, ": kept entry differs from A at ", i
          call exit(1)
        end if
        minKept = min(minKept, abs(dense(i)))
      else
        maxDropped = max(maxDropped, abs(denseA(i)))
      end if
    end do
    if (minKept <= maxDropped) then
      write(*,*) "FAILED! ", what, ": kept ", minKept, " not above dropped ", maxDropped
      call exit(1)
    end if
  end subroutine check_percentage

  subroutine run_s()
    real(c_float), target :: hA(9), hValA(5), thr
    real(c_float), parameter :: pctCsr = 40_c_float, pctDense = 50_c_float
    integer(c_int), target :: nnzC
    integer(c_size_t), target :: bufSize
    type(c_ptr) :: dA, dValA, dValC, dRowC, dColC, dBuf

    hA = real(denseA, c_float)
    hValA = real(csrA, c_float)
    thr = 2.5_c_float

    call hipCheck(hipMalloc(dA, int(9*4, c_size_t)))
    call hipCheck(hipMalloc(dValA, int(nnzA*4, c_size_t)))
    ! C arrays sized for the worst case (every dense entry kept).
    call hipCheck(hipMalloc(dValC, int(9*4, c_size_t)))
    call hipCheck(hipMalloc(dRowC, int((m+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dColC, int(9*4, c_size_t)))
    call hipCheck(hipMemcpy(dA, c_loc(hA(1)), int(9*4, c_size_t), hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dValA, c_loc(hValA(1)), int(nnzA*4, c_size_t), hipMemcpyHostToDevice))

    ! Dense to CSR by threshold.
    bufSize = 0
    call rocsparseCheck(rocsparse_sprune_dense2csr_buffer_size(handle, m, n, dA, lda, c_loc(thr), descrC, &
         dValC, dRowC, dColC, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    nnzC = -1
    call rocsparseCheck(rocsparse_sprune_dense2csr_nnz(handle, m, n, dA, lda, c_loc(thr), descrC, dRowC, &
         c_loc(nnzC), dBuf))
    call hipCheck(hipDeviceSynchronize())
    call rocsparseCheck(rocsparse_sprune_dense2csr(handle, m, n, dA, lda, c_loc(thr), descrC, dValC, dRowC, &
         dColC, dBuf))
    call fetch_s("sprune_dense2csr", nnzC, dRowC, dValC, dColC, .true.)
    call hipCheck(hipFree(dBuf))

    ! CSR to CSR by threshold.
    bufSize = 0
    call rocsparseCheck(rocsparse_sprune_csr2csr_buffer_size(handle, m, n, nnzA, descrA, dValA, dRowA, dColA, &
         c_loc(thr), descrC, dValC, dRowC, dColC, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    nnzC = -1
    call rocsparseCheck(rocsparse_sprune_csr2csr_nnz(handle, m, n, nnzA, descrA, dValA, dRowA, dColA, &
         c_loc(thr), descrC, dRowC, c_loc(nnzC), dBuf))
    call hipCheck(hipDeviceSynchronize())
    call rocsparseCheck(rocsparse_sprune_csr2csr(handle, m, n, nnzA, descrA, dValA, dRowA, dColA, &
         c_loc(thr), descrC, dValC, dRowC, dColC, dBuf))
    call fetch_s("sprune_csr2csr", nnzC, dRowC, dValC, dColC, .true.)
    call hipCheck(hipFree(dBuf))

    ! Dense to CSR by percentage.
    bufSize = 0
    call rocsparseCheck(rocsparse_sprune_dense2csr_by_percentage_buffer_size(handle, m, n, dA, lda, pctDense, &
         descrC, dValC, dRowC, dColC, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    nnzC = -1
    call rocsparseCheck(rocsparse_sprune_dense2csr_nnz_by_percentage(handle, m, n, dA, lda, pctDense, &
         descrC, dRowC, c_loc(nnzC), info, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call rocsparseCheck(rocsparse_sprune_dense2csr_by_percentage(handle, m, n, dA, lda, pctDense, &
         descrC, dValC, dRowC, dColC, info, dBuf))
    call fetch_s("sprune_dense2csr_by_percentage", nnzC, dRowC, dValC, dColC, .false.)
    call hipCheck(hipFree(dBuf))

    ! CSR to CSR by percentage.
    bufSize = 0
    call rocsparseCheck(rocsparse_sprune_csr2csr_by_percentage_buffer_size(handle, m, n, nnzA, descrA, dValA, &
         dRowA, dColA, pctCsr, descrC, dValC, dRowC, dColC, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    nnzC = -1
    call rocsparseCheck(rocsparse_sprune_csr2csr_nnz_by_percentage(handle, m, n, nnzA, descrA, dValA, &
         dRowA, dColA, pctCsr, descrC, dRowC, c_loc(nnzC), info, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call rocsparseCheck(rocsparse_sprune_csr2csr_by_percentage(handle, m, n, nnzA, descrA, dValA, &
         dRowA, dColA, pctCsr, descrC, dValC, dRowC, dColC, info, dBuf))
    call fetch_s("sprune_csr2csr_by_percentage", nnzC, dRowC, dValC, dColC, .false.)
    call hipCheck(hipFree(dBuf))

    call hipCheck(hipFree(dColC))
    call hipCheck(hipFree(dRowC))
    call hipCheck(hipFree(dValC))
    call hipCheck(hipFree(dValA))
    call hipCheck(hipFree(dA))

  end subroutine run_s

  ! Copies the pruned CSR matrix back and checks it (exact threshold result or percentage result).
  subroutine fetch_s(what, nnzC, dRowC, dValC, dColC, exact)
    character(*), intent(in) :: what
    integer(c_int), intent(in) :: nnzC
    type(c_ptr), intent(in) :: dRowC, dValC, dColC
    logical, intent(in) :: exact
    real(c_float), target :: hValC(9)
    integer(c_int), target :: hRowC(4), hColC(9)

    call hipCheck(hipDeviceSynchronize())
    if (nnzC < 0 .or. nnzC > 9) then
      write(*,*) "FAILED! ", what, ": nnz ", nnzC
      call exit(1)
    end if
    hValC = 0
    hColC = -1
    call hipCheck(hipMemcpy(c_loc(hRowC(1)), dRowC, int((m+1)*4, c_size_t), hipMemcpyDeviceToHost))
    if (nnzC > 0) then
      call hipCheck(hipMemcpy(c_loc(hValC(1)), dValC, int(nnzC,c_size_t)*4, hipMemcpyDeviceToHost))
      call hipCheck(hipMemcpy(c_loc(hColC(1)), dColC, int(nnzC,c_size_t)*4, hipMemcpyDeviceToHost))
    end if
    if (exact) then
      call check_exact(what, nnzC, hRowC, hColC(1:4), real(hValC(1:4), c_double))
    else
      call check_percentage(what, nnzC, hRowC, hColC, real(hValC, c_double))
    end if
  end subroutine fetch_s

  subroutine run_d()
    real(c_double), target :: hA(9), hValA(5), thr
    real(c_double), parameter :: pctCsr = 40_c_double, pctDense = 50_c_double
    integer(c_int), target :: nnzC
    integer(c_size_t), target :: bufSize
    type(c_ptr) :: dA, dValA, dValC, dRowC, dColC, dBuf

    hA = real(denseA, c_double)
    hValA = real(csrA, c_double)
    thr = 2.5_c_double

    call hipCheck(hipMalloc(dA, int(9*8, c_size_t)))
    call hipCheck(hipMalloc(dValA, int(nnzA*8, c_size_t)))
    ! C arrays sized for the worst case (every dense entry kept).
    call hipCheck(hipMalloc(dValC, int(9*8, c_size_t)))
    call hipCheck(hipMalloc(dRowC, int((m+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dColC, int(9*4, c_size_t)))
    call hipCheck(hipMemcpy(dA, c_loc(hA(1)), int(9*8, c_size_t), hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dValA, c_loc(hValA(1)), int(nnzA*8, c_size_t), hipMemcpyHostToDevice))

    ! Dense to CSR by threshold.
    bufSize = 0
    call rocsparseCheck(rocsparse_dprune_dense2csr_buffer_size(handle, m, n, dA, lda, c_loc(thr), descrC, &
         dValC, dRowC, dColC, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    nnzC = -1
    call rocsparseCheck(rocsparse_dprune_dense2csr_nnz(handle, m, n, dA, lda, c_loc(thr), descrC, dRowC, &
         c_loc(nnzC), dBuf))
    call hipCheck(hipDeviceSynchronize())
    call rocsparseCheck(rocsparse_dprune_dense2csr(handle, m, n, dA, lda, c_loc(thr), descrC, dValC, dRowC, &
         dColC, dBuf))
    call fetch_d("dprune_dense2csr", nnzC, dRowC, dValC, dColC, .true.)
    call hipCheck(hipFree(dBuf))

    ! CSR to CSR by threshold.
    bufSize = 0
    call rocsparseCheck(rocsparse_dprune_csr2csr_buffer_size(handle, m, n, nnzA, descrA, dValA, dRowA, dColA, &
         c_loc(thr), descrC, dValC, dRowC, dColC, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    nnzC = -1
    call rocsparseCheck(rocsparse_dprune_csr2csr_nnz(handle, m, n, nnzA, descrA, dValA, dRowA, dColA, &
         c_loc(thr), descrC, dRowC, c_loc(nnzC), dBuf))
    call hipCheck(hipDeviceSynchronize())
    call rocsparseCheck(rocsparse_dprune_csr2csr(handle, m, n, nnzA, descrA, dValA, dRowA, dColA, &
         c_loc(thr), descrC, dValC, dRowC, dColC, dBuf))
    call fetch_d("dprune_csr2csr", nnzC, dRowC, dValC, dColC, .true.)
    call hipCheck(hipFree(dBuf))

    ! Dense to CSR by percentage.
    bufSize = 0
    call rocsparseCheck(rocsparse_dprune_dense2csr_by_percentage_buffer_size(handle, m, n, dA, lda, pctDense, &
         descrC, dValC, dRowC, dColC, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    nnzC = -1
    call rocsparseCheck(rocsparse_dprune_dense2csr_nnz_by_percentage(handle, m, n, dA, lda, pctDense, &
         descrC, dRowC, c_loc(nnzC), info, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call rocsparseCheck(rocsparse_dprune_dense2csr_by_percentage(handle, m, n, dA, lda, pctDense, &
         descrC, dValC, dRowC, dColC, info, dBuf))
    call fetch_d("dprune_dense2csr_by_percentage", nnzC, dRowC, dValC, dColC, .false.)
    call hipCheck(hipFree(dBuf))

    ! CSR to CSR by percentage.
    bufSize = 0
    call rocsparseCheck(rocsparse_dprune_csr2csr_by_percentage_buffer_size(handle, m, n, nnzA, descrA, dValA, &
         dRowA, dColA, pctCsr, descrC, dValC, dRowC, dColC, info, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    nnzC = -1
    call rocsparseCheck(rocsparse_dprune_csr2csr_nnz_by_percentage(handle, m, n, nnzA, descrA, dValA, &
         dRowA, dColA, pctCsr, descrC, dRowC, c_loc(nnzC), info, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call rocsparseCheck(rocsparse_dprune_csr2csr_by_percentage(handle, m, n, nnzA, descrA, dValA, &
         dRowA, dColA, pctCsr, descrC, dValC, dRowC, dColC, info, dBuf))
    call fetch_d("dprune_csr2csr_by_percentage", nnzC, dRowC, dValC, dColC, .false.)
    call hipCheck(hipFree(dBuf))

    call hipCheck(hipFree(dColC))
    call hipCheck(hipFree(dRowC))
    call hipCheck(hipFree(dValC))
    call hipCheck(hipFree(dValA))
    call hipCheck(hipFree(dA))

  end subroutine run_d

  ! Copies the pruned CSR matrix back and checks it (exact threshold result or percentage result).
  subroutine fetch_d(what, nnzC, dRowC, dValC, dColC, exact)
    character(*), intent(in) :: what
    integer(c_int), intent(in) :: nnzC
    type(c_ptr), intent(in) :: dRowC, dValC, dColC
    logical, intent(in) :: exact
    real(c_double), target :: hValC(9)
    integer(c_int), target :: hRowC(4), hColC(9)

    call hipCheck(hipDeviceSynchronize())
    if (nnzC < 0 .or. nnzC > 9) then
      write(*,*) "FAILED! ", what, ": nnz ", nnzC
      call exit(1)
    end if
    hValC = 0
    hColC = -1
    call hipCheck(hipMemcpy(c_loc(hRowC(1)), dRowC, int((m+1)*4, c_size_t), hipMemcpyDeviceToHost))
    if (nnzC > 0) then
      call hipCheck(hipMemcpy(c_loc(hValC(1)), dValC, int(nnzC,c_size_t)*8, hipMemcpyDeviceToHost))
      call hipCheck(hipMemcpy(c_loc(hColC(1)), dColC, int(nnzC,c_size_t)*4, hipMemcpyDeviceToHost))
    end if
    if (exact) then
      call check_exact(what, nnzC, hRowC, hColC(1:4), real(hValC(1:4), c_double))
    else
      call check_percentage(what, nnzC, hRowC, hColC, real(hValC, c_double))
    end if
  end subroutine fetch_d

end program rocsparse_prune_variants
