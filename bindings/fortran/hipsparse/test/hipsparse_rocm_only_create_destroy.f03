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
! hipSPARSE objects without a cuSPARSE 12 counterpart: create and destroy
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! Creates and destroys a HYB matrix structure, a csrgemm2 info structure and a
! COO AoS generic sparse matrix descriptor. The COO AoS matrix is the 4x4
! diagonal matrix diag(1, 2, 3, 4), its index array holds the (row, column)
! pairs one after the other. Every call must succeed and return a non null
! object, and hipsparseSpMatGetFormat must report HIPSPARSE_FORMAT_COO_AOS.
!
! These routines are only bound on the ROCm backend.
!!!!!!!!!!!!!!
!
program hipsparse_rocm_only_create_destroy
  use iso_c_binding
  use hip
  use hipsparse

  implicit none

  integer(c_int64_t), parameter :: n = 4, nnz = 4
  integer(c_int), target :: h_ind(8) = (/0, 0, 1, 1, 2, 2, 3, 3/)
  real(c_double), target :: h_val(4) = (/1, 2, 3, 4/)

  type(c_ptr) :: hyb = c_null_ptr, csrgemm2 = c_null_ptr, coo_aos = c_null_ptr
  type(c_ptr) :: d_ind = c_null_ptr, d_val = c_null_ptr
  integer(kind(HIPSPARSE_FORMAT_CSR)) :: fmt

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_rocm_only_create_destroy' (Fortran 2003 interfaces) - "

  call hipsparseCheck(hipsparseCreateHybMat(hyb))
  if (.not. c_associated(hyb)) then
     write(*,*) "FAILED! hipsparseCreateHybMat returned a null pointer"
     stop 1
  end if

  call hipsparseCheck(hipsparseCreateCsrgemm2Info(csrgemm2))
  if (.not. c_associated(csrgemm2)) then
     write(*,*) "FAILED! hipsparseCreateCsrgemm2Info returned a null pointer"
     stop 1
  end if

  call hipCheck(hipMalloc(d_ind, 8_c_size_t * 4))
  call hipCheck(hipMalloc(d_val, 4_c_size_t * 8))
  call hipCheck(hipMemcpy(d_ind, c_loc(h_ind(1)), 8_c_size_t * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val, c_loc(h_val(1)), 4_c_size_t * 8, hipMemcpyHostToDevice))

  call hipsparseCheck(hipsparseCreateCooAoS(coo_aos, n, n, nnz, d_ind, d_val, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  if (.not. c_associated(coo_aos)) then
     write(*,*) "FAILED! hipsparseCreateCooAoS returned a null descriptor"
     stop 1
  end if
  fmt = -1
  call hipsparseCheck(hipsparseSpMatGetFormat(coo_aos, fmt))
  if (fmt /= HIPSPARSE_FORMAT_COO_AOS) then
     write(*,*) "FAILED! hipsparseSpMatGetFormat(COO AoS) returned ", fmt, " expected ", HIPSPARSE_FORMAT_COO_AOS
     stop 1
  end if

  call hipsparseCheck(hipsparseDestroySpMat(coo_aos))
  call hipCheck(hipFree(d_val))
  call hipCheck(hipFree(d_ind))
  call hipsparseCheck(hipsparseDestroyCsrgemm2Info(csrgemm2))
  call hipsparseCheck(hipsparseDestroyHybMat(hyb))

  write(*,*) "PASSED!"

end program hipsparse_rocm_only_create_destroy
