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

!!!!!!!!!!!!!/
! zcsr2csc example (double-complex CSR -> CSC conversion / sparse transpose,
! Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! Converting A from CSR to CSC is equivalent to producing the CSR of A**T
! (structural transpose; values are permuted, not conjugated). We check the
! resulting csc_col_ptr / csc_row_ind / csc_val against the transpose built on the host.
!
! f2003 style: device buffers are type(c_ptr) allocated by byte count; host data
! is moved with hipMemcpy + c_loc.
!!!!!!!!!!!!!!/
!
program hipsparse_zcsr2csc
  use iso_c_binding
  use hip
  use hipsparse

  implicit none
  integer :: i, j, k, q

  ! 3x4 sparse matrix in CSR (0-based), non-square and structurally non-symmetric, so
  ! a routine passing row_ptr/col_ind through as col_ptr/row_ind would be caught:
  !   A = [[a1,0,a2,0],[0,a3,0,a4],[a5,0,0,a6]]
  integer(c_int), parameter :: M = 3, N = 4, nnz = 6

  integer(c_int), target :: h_csr_row_ptr(M+1) = (/0, 2, 4, 6/)
  integer(c_int), target :: h_csr_col_ind(nnz) = (/0, 2, 1, 3, 0, 3/)
  complex(c_double_complex), target :: h_csr_val(nnz) = &
    (/ (1.d0,1.d0),(2.d0,-1.d0),(3.d0,0.d0),(4.d0,2.d0),(5.d0,-1.d0),(6.d0,3.d0) /)

  ! Expected CSC (= CSR of the transpose; values permuted, not conjugated), built below
  integer(c_int) :: h_exp_col_ptr(N+1), h_exp_row_ind(nnz)
  complex(c_double_complex) :: h_exp_val(nnz)

  integer(c_int), target :: h_csc_col_ptr(N+1)
  integer(c_int), target :: h_csc_row_ind(nnz)
  complex(c_double_complex), target :: h_csc_val(nnz)

  integer(c_size_t) :: size_rp = M+1, size_cp = N+1, size_nz = nnz

  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: d_csr_row_ptr, d_csr_col_ind, d_csr_val
  type(c_ptr) :: d_csc_col_ptr, d_csc_row_ind, d_csc_val

  real(c_double) :: error
  real(c_double), parameter :: error_max = 10 * epsilon(error_max)

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_zcsr2csc' (Fortran 2003 interfaces) - "

  ! Expected CSC: walk the columns in order and collect their entries by row
  k = 0
  h_exp_col_ptr(1) = 0
  do j = 0, N-1
    do i = 1, M
      do q = h_csr_row_ptr(i) + 1, h_csr_row_ptr(i+1)
        if (h_csr_col_ind(q) == j) then
          k = k + 1
          h_exp_row_ind(k) = i - 1
          h_exp_val(k) = h_csr_val(q)
        end if
      end do
    end do
    h_exp_col_ptr(j+2) = k
  end do

  ! Allocate device memory and copy the CSR matrix to device
  call hipCheck(hipMalloc(d_csr_row_ptr, size_rp * 4))
  call hipCheck(hipMalloc(d_csr_col_ind, size_nz * 4))
  call hipCheck(hipMalloc(d_csr_val,     size_nz * 16))
  call hipCheck(hipMalloc(d_csc_col_ptr, size_cp * 4))
  call hipCheck(hipMalloc(d_csc_row_ind, size_nz * 4))
  call hipCheck(hipMalloc(d_csc_val,     size_nz * 16))
  call hipCheck(hipMemcpy(d_csr_row_ptr, c_loc(h_csr_row_ptr(1)), size_rp * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_csr_col_ind, c_loc(h_csr_col_ind(1)), size_nz * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_csr_val,     c_loc(h_csr_val(1)),     size_nz * 16, hipMemcpyHostToDevice))

  ! Create handle and convert CSR -> CSC (numeric: also permute values)
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseZcsr2csc(handle, M, N, nnz, &
                          d_csr_val, d_csr_row_ptr, d_csr_col_ind, &
                          d_csc_val, d_csc_row_ind, d_csc_col_ptr, &
                          HIPSPARSE_ACTION_NUMERIC, HIPSPARSE_INDEX_BASE_ZERO))
  call hipCheck(hipDeviceSynchronize())

  ! Copy the result back to host
  call hipCheck(hipMemcpy(c_loc(h_csc_col_ptr(1)), d_csc_col_ptr, size_cp * 4, hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(h_csc_row_ind(1)), d_csc_row_ind, size_nz * 4, hipMemcpyDeviceToHost))
  call hipCheck(hipMemcpy(c_loc(h_csc_val(1)),     d_csc_val,     size_nz * 16, hipMemcpyDeviceToHost))

  ! Verify structure and values
  do i = 1,N+1
    if(h_csc_col_ptr(i) /= h_exp_col_ptr(i)) then
        write(*,*) "FAILED! csc_col_ptr(", i, ") = ", h_csc_col_ptr(i), " expected ", h_exp_col_ptr(i)
        call exit(1)
    end if
  end do
  do i = 1,nnz
    if(h_csc_row_ind(i) /= h_exp_row_ind(i)) then
        write(*,*) "FAILED! csc_row_ind(", i, ") = ", h_csc_row_ind(i), " expected ", h_exp_row_ind(i)
        call exit(1)
    end if
    error = abs(h_csc_val(i) - h_exp_val(i))
    if(error .gt. error_max) then
        write(*,*) "FAILED! csc_val(", i, ") = ", h_csc_val(i), " expected ", h_exp_val(i)
        call exit(1)
    end if
  end do

  ! Clean up
  call hipsparseCheck(hipsparseDestroy(handle))
  call hipCheck(hipFree(d_csr_row_ptr))
  call hipCheck(hipFree(d_csr_col_ind))
  call hipCheck(hipFree(d_csr_val))
  call hipCheck(hipFree(d_csc_col_ptr))
  call hipCheck(hipFree(d_csc_row_ind))
  call hipCheck(hipFree(d_csc_val))
  call hipCheck(hipDeviceReset())

  write(*,*) "PASSED!"

end program hipsparse_zcsr2csc
