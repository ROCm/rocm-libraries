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
! zcsrgemm example (double-complex sparse-matrix sparse-matrix multiply,
! C = A*B)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! Two-phase flow with the classic hipSPARSE API: XcsrgemmNnz fills row_ptr_C and
! the total nnz, then Zcsrgemm computes the values. Here B = A, so C = A*A;
! the expected CSR arrays come from a dense matmul of the same A.
!
! NOTE: device buffers are passed via c_loc(...), which selects the c_ptr
! form of the generic. nnzTotal is a host int (hipSPARSE default pointer mode).
!!!!!!!!!!!!!!/
!
program hipsparse_zcsrgemm
  use iso_c_binding
  use hip
  use hipsparse

  implicit none
  integer :: i, j

  ! Sparse A (3x3) in CSR (0-based):  A = [[a1,a2,0],[0,0,a3],[a4,0,0]]
  ! C = A*A = [[a1*a1, a1*a2, a2*a3],[a3*a4, 0, 0],[a4*a1, a4*a2, 0]]  (6 nonzeros)
  ! A is structurally non-symmetric and C's pattern differs from A's, so a routine
  ! that passed the structure of A through would be caught.
  integer(c_int), parameter :: M = 3, N = 3, K = 3, nnz_A = 4

  integer(c_int) :: h_csr_row_ptr(4) = (/0, 2, 3, 4/)
  integer(c_int) :: h_csr_col_ind(4) = (/0, 1, 2, 0/)
  complex(c_double_complex) :: h_csr_val(4) = (/ (1.d0,1.d0),(2.d0,-1.d0),(3.d0,1.d0),(4.d0,2.d0) /)

  ! Expected C, extracted from the dense product (no entry of C is a sum, so
  ! its numerical and structural patterns agree)
  integer(c_int) :: h_exp_row_ptr(4), h_exp_col_ind(M*N), exp_nnz
  complex(c_double_complex) :: h_exp_val(M*N)
  complex(c_double_complex) :: A_dense(3,3), C_dense(3,3)

  integer(c_int) :: h_row_ptr_C(4)
  integer(c_int), target :: nnz_C

  integer(c_int), pointer :: d_csr_row_ptr(:), d_csr_col_ind(:)
  complex(c_double_complex), pointer :: d_csr_val(:)
  integer(c_int), pointer :: d_row_ptr_C(:), d_col_ind_C(:)
  complex(c_double_complex), pointer :: d_val_C(:)

  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: descr_A, descr_B, descr_C

  real(c_double) :: error
  real(c_double), parameter :: error_max = 10 * epsilon(error_max)

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_zcsrgemm' (Fortran 2008 interfaces) - "

  ! Build the expected product densely, then read its CSR arrays off row by row
  A_dense = (0.0_c_double, 0.0_c_double)
  do i = 1, M
    do j = h_csr_row_ptr(i) + 1, h_csr_row_ptr(i+1)
      A_dense(i, h_csr_col_ind(j) + 1) = h_csr_val(j)
    end do
  end do
  C_dense = matmul(A_dense, A_dense)
  exp_nnz = 0
  h_exp_row_ptr(1) = 0
  do i = 1, M
    do j = 1, N
      if (C_dense(i,j) /= (0.0_c_double, 0.0_c_double)) then
        exp_nnz = exp_nnz + 1
        h_exp_col_ind(exp_nnz) = j - 1
        h_exp_val(exp_nnz) = C_dense(i,j)
      end if
    end do
    h_exp_row_ptr(i+1) = exp_nnz
  end do

  ! Create handle and matrix descriptors
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descr_A))
  call hipsparseCheck(hipsparseCreateMatDescr(descr_B))
  call hipsparseCheck(hipsparseCreateMatDescr(descr_C))

  ! Allocate device memory and copy A (B aliases A)
  call hipCheck(hipMalloc(d_csr_row_ptr, source=h_csr_row_ptr))
  call hipCheck(hipMalloc(d_csr_col_ind, source=h_csr_col_ind))
  call hipCheck(hipMalloc(d_csr_val,     source=h_csr_val))
  call hipCheck(hipMalloc(d_row_ptr_C,   mold=h_row_ptr_C))

  ! Phase 1: compute the sparsity of C (row_ptr_C + total nnz_C)
  call hipsparseCheck(hipsparseXcsrgemmNnz(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
                          M, N, K, descr_A, nnz_A, c_loc(d_csr_row_ptr(1)), c_loc(d_csr_col_ind(1)), &
                          descr_B, nnz_A, c_loc(d_csr_row_ptr(1)), c_loc(d_csr_col_ind(1)), &
                          descr_C, c_loc(d_row_ptr_C(1)), c_loc(nnz_C)))

  ! Check nnz_C before it sizes any allocation or copy
  if(nnz_C /= exp_nnz) then
    write(*,*) "FAILED! nnz_C = ", nnz_C, " expected ", exp_nnz
    call exit(1)
  end if

  ! Allocate C column indices and values now that nnz_C is known
  call hipCheck(hipMalloc(d_col_ind_C, dims=(/nnz_C/)))
  call hipCheck(hipMalloc(d_val_C,     dims=(/nnz_C/)))

  ! Phase 2: compute the values of C
  call hipsparseCheck(hipsparseZcsrgemm(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
                          M, N, K, descr_A, nnz_A, c_loc(d_csr_val(1)), c_loc(d_csr_row_ptr(1)), c_loc(d_csr_col_ind(1)), &
                          descr_B, nnz_A, c_loc(d_csr_val(1)), c_loc(d_csr_row_ptr(1)), c_loc(d_csr_col_ind(1)), &
                          descr_C, c_loc(d_val_C(1)), c_loc(d_row_ptr_C(1)), c_loc(d_col_ind_C(1))))
  call hipCheck(hipDeviceSynchronize())

  ! Copy the C structure back to host
  call hipCheck(hipMemcpy(h_row_ptr_C, d_row_ptr_C, hipMemcpyDeviceToHost))

  ! Verify row pointers
  do i = 1,M+1
    if(h_row_ptr_C(i) /= h_exp_row_ptr(i)) then
        write(*,*) "FAILED! row_ptr_C(", i, ") = ", h_row_ptr_C(i), " expected ", h_exp_row_ptr(i)
        call exit(1)
    end if
  end do

  ! Verify column indices and values
  block
    integer(c_int) :: h_col_ind_C(nnz_C)
    complex(c_double_complex) :: h_val_C(nnz_C)
    call hipCheck(hipMemcpy(h_col_ind_C, d_col_ind_C, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(h_val_C,     d_val_C,     hipMemcpyDeviceToHost))
    do i = 1,nnz_C
      if(h_col_ind_C(i) /= h_exp_col_ind(i)) then
          write(*,*) "FAILED! col_ind_C(", i, ") = ", h_col_ind_C(i), " expected ", h_exp_col_ind(i)
          call exit(1)
      end if
      error = abs(h_val_C(i) - h_exp_val(i)) / max(abs(h_exp_val(i)), 1.0_c_double)
      if(error .gt. error_max) then
          write(*,*) "FAILED! val_C(", i, ") = ", h_val_C(i), " expected ", h_exp_val(i)
          call exit(1)
      end if
    end do
  end block

  ! Clean up
  call hipCheck(hipFree(d_col_ind_C))
  call hipCheck(hipFree(d_val_C))
  call hipCheck(hipFree(d_csr_row_ptr))
  call hipCheck(hipFree(d_csr_col_ind))
  call hipCheck(hipFree(d_csr_val))
  call hipCheck(hipFree(d_row_ptr_C))
  call hipsparseCheck(hipsparseDestroyMatDescr(descr_A))
  call hipsparseCheck(hipsparseDestroyMatDescr(descr_B))
  call hipsparseCheck(hipsparseDestroyMatDescr(descr_C))
  call hipsparseCheck(hipsparseDestroy(handle))
  call hipCheck(hipDeviceReset())

  write(*,*) "PASSED!"

end program hipsparse_zcsrgemm
