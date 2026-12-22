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
! hipsparse SpMV example (double complex, y = alpha*A*x + beta*y, Fortran 2003)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! Generic API: build a CSR descriptor for A and dense-vector descriptors for x
! and y, query the workspace with SpMV_bufferSize, then run SpMV. Result is
! checked against a dense host reference. Uses HIPSPARSE_SPMV_ALG_DEFAULT.
!
! f2003 style: device buffers are type(c_ptr) allocated by byte count; host data
! is moved with hipMemcpy + c_loc.
!!!!!!!!!!!!!!
!
program hipsparse_zspmv_devptr
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer :: i

  integer(c_int), parameter :: M = 3, N = 3, nnz = 5
  integer(c_int), target :: h_csr_row_ptr(4) = (/0, 2, 3, 5/)
  integer(c_int), target :: h_csr_col_ind(5) = (/0, 2, 1, 0, 2/)
  complex(c_double_complex), target :: h_csr_val(5) = (/ &
    (1.0d0,1.0d0), (2.0d0,0.0d0), (3.0d0,1.0d0), (4.0d0,0.0d0), (5.0d0,1.0d0)/)
  complex(c_double_complex), target :: h_x(3) = (/(1.0d0,0.0d0), (2.0d0,1.0d0), (3.0d0,0.0d0)/)
  complex(c_double_complex), target :: h_y(3) = (/(1.0d0,1.0d0), (0.0d0,-2.0d0), (2.0d0,0.0d0)/)   ! initial y
  complex(c_double_complex) :: h_dense(3,3), h_expected(3)
  complex(c_double_complex), allocatable, target :: alpha, beta

  ! Device-resident copies of the dual-mode scalars; the library reads them
  ! from device memory because the handle is in device pointer mode.
  type(c_ptr) :: d_alpha = c_null_ptr
  type(c_ptr) :: d_beta = c_null_ptr

  type(c_ptr) :: d_csr_row_ptr, d_csr_col_ind, d_csr_val, d_x, d_y
  type(c_ptr) :: handle, matA, vecX, vecY, d_buffer
  integer(c_size_t) :: buffer_size

  real(c_double) :: error
  real(c_double), parameter :: error_max = 1.0d-11
  ! On the heap, so 16-byte aligned: the CUDA backend accesses a
  ! cuDoubleComplex scalar with an aligned load or store.
  allocate(alpha, beta)
  alpha = (2.0d0,1.0d0)
  beta = (3.0d0,-1.0d0)

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_zspmv_devptr' (Fortran 2003 interfaces) - "

  h_dense = (0.0d0,0.0d0)
  h_dense(1,1) = (1.0d0,1.0d0); h_dense(1,3) = (2.0d0,0.0d0)
  h_dense(2,2) = (3.0d0,1.0d0)
  h_dense(3,1) = (4.0d0,0.0d0); h_dense(3,3) = (5.0d0,1.0d0)
  ! alpha and beta are neither 1 nor 0 and y starts nonzero, so a scalar that is
  ! dropped, swapped or read from the wrong address changes the result.
  h_expected = alpha * matmul(h_dense, h_x) + beta * h_y

  call hipCheck(hipMalloc(d_csr_row_ptr, int(M+1,c_size_t) * 4))
  call hipCheck(hipMalloc(d_csr_col_ind, int(nnz,c_size_t) * 4))
  call hipCheck(hipMalloc(d_csr_val,     int(nnz,c_size_t) * 16))
  call hipCheck(hipMalloc(d_x,           int(N,c_size_t)   * 16))
  call hipCheck(hipMalloc(d_y,           int(M,c_size_t)   * 16))
  call hipCheck(hipMemcpy(d_csr_row_ptr, c_loc(h_csr_row_ptr(1)), int(M+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_csr_col_ind, c_loc(h_csr_col_ind(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_csr_val,     c_loc(h_csr_val(1)),     int(nnz,c_size_t) * 16, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_x,           c_loc(h_x(1)),           int(N,c_size_t)   * 16, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_y,           c_loc(h_y(1)),           int(M,c_size_t)   * 16, hipMemcpyHostToDevice))

  call hipsparseCheck(hipsparseCreate(handle))

  ! Switch to device pointer mode and stage the scalars in device memory
  call hipsparseCheck(hipsparseSetPointerMode(handle, HIPSPARSE_POINTER_MODE_DEVICE))
  call hipCheck(hipMalloc(d_alpha, 16_c_size_t))
  call hipCheck(hipMalloc(d_beta, 16_c_size_t))
  call hipCheck(hipMemcpy(d_alpha, c_loc(alpha), 16_c_size_t, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_beta, c_loc(beta), 16_c_size_t, hipMemcpyHostToDevice))
  call hipsparseCheck(hipsparseCreateCsr(matA, int(M,c_int64_t), int(N,c_int64_t), int(nnz,c_int64_t), &
       d_csr_row_ptr, d_csr_col_ind, d_csr_val, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_C_64F))
  call hipsparseCheck(hipsparseCreateDnVec(vecX, int(N,c_int64_t), d_x, HIP_C_64F))
  call hipsparseCheck(hipsparseCreateDnVec(vecY, int(M,c_int64_t), d_y, HIP_C_64F))

  call hipsparseCheck(hipsparseSpMV_bufferSize(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
       d_alpha, matA, vecX, d_beta, vecY, HIP_C_64F, HIPSPARSE_SPMV_ALG_DEFAULT, buffer_size))
  ! hipSPARSE requires a null buffer when the queried size is 0; a non-null
  ! (dummy) pointer makes SpMV return HIPSPARSE_STATUS_INVALID_VALUE.
  d_buffer = c_null_ptr
  if (buffer_size > 0) call hipCheck(hipMalloc(d_buffer, buffer_size))
  call hipsparseCheck(hipsparseSpMV(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
       d_alpha, matA, vecX, d_beta, vecY, HIP_C_64F, HIPSPARSE_SPMV_ALG_DEFAULT, d_buffer))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipMemcpy(c_loc(h_y(1)), d_y, int(M,c_size_t) * 16, hipMemcpyDeviceToHost))

  do i = 1, M
    error = abs(h_y(i) - h_expected(i)) / max(abs(h_expected(i)), 1.0_c_double)
    if(error .gt. error_max) then
        write(*,*) "FAILED! y(", i, ") = ", h_y(i), " expected ", h_expected(i); call exit(1)
    end if
  end do

  call hipsparseCheck(hipsparseDestroyDnVec(vecX))
  call hipsparseCheck(hipsparseDestroyDnVec(vecY))
  call hipsparseCheck(hipsparseDestroySpMat(matA))
  call hipsparseCheck(hipsparseDestroy(handle))
  call hipCheck(hipFree(d_csr_row_ptr)); call hipCheck(hipFree(d_csr_col_ind))
  call hipCheck(hipFree(d_csr_val)); call hipCheck(hipFree(d_x)); call hipCheck(hipFree(d_y))
  if (c_associated(d_buffer)) call hipCheck(hipFree(d_buffer))
  call hipCheck(hipFree(d_alpha))
  call hipCheck(hipFree(d_beta))
  write(*,*) "PASSED!"
end program hipsparse_zspmv_devptr
