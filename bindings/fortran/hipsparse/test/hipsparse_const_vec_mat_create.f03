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
! hipSPARSE const generic vector and dense matrix descriptors: create and destroy
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! Creates a const sparse vector (size 8, 4 nonzeros), a const dense vector
! (size 4) and a const 4x3 column major dense matrix (ld 4) on device arrays.
! Every create must succeed and return a non null descriptor, and the matching
! const getter must return the sizes, value type and device pointer the
! descriptor was built with. The descriptors are destroyed in the reverse order.
!!!!!!!!!!!!!!
!
program hipsparse_const_vec_mat_create
  use iso_c_binding
  use hip
  use hipsparse

  implicit none

  integer(c_int64_t), parameter :: vsize = 8, vnnz = 4, m = 4, n = 3
  integer(c_int), target :: h_idx(4) = (/0, 2, 5, 7/)
  real(c_double), target :: h_val(12) = (/1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12/)

  type(c_ptr) :: d_idx = c_null_ptr, d_val = c_null_ptr
  type(c_ptr) :: spvec = c_null_ptr, dnvec = c_null_ptr, dnmat = c_null_ptr
  type(c_ptr) :: p_idx, p_val
  integer(c_int64_t) :: r_out, c_out, ld_out, nnz_out
  integer(kind(HIPSPARSE_INDEX_16U)) :: it
  integer(kind(HIPSPARSE_INDEX_BASE_ZERO)) :: base
  integer(kind(HIPSPARSE_ORDER_COLUMN)) :: order
  integer(c_int) :: vt

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_const_vec_mat_create' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(d_idx, 4_c_size_t * 4))
  call hipCheck(hipMalloc(d_val, 12_c_size_t * 8))
  call hipCheck(hipMemcpy(d_idx, c_loc(h_idx(1)), 4_c_size_t * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val, c_loc(h_val(1)), 12_c_size_t * 8, hipMemcpyHostToDevice))

  ! Const sparse vector
  call hipsparseCheck(hipsparseCreateConstSpVec(spvec, vsize, vnnz, d_idx, d_val, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call check_created(spvec, "hipsparseCreateConstSpVec")
  r_out = -1; nnz_out = -1; it = -1; base = -1; vt = -1
  p_idx = c_null_ptr; p_val = c_null_ptr
  call hipsparseCheck(hipsparseConstSpVecGet(spvec, r_out, nnz_out, p_idx, p_val, it, base, vt))
  if (r_out /= vsize .or. nnz_out /= vnnz .or. it /= HIPSPARSE_INDEX_32I .or. &
      base /= HIPSPARSE_INDEX_BASE_ZERO .or. vt /= HIP_R_64F) then
     write(*,*) "FAILED! hipsparseConstSpVecGet returned ", r_out, nnz_out, it, base, vt
     stop 1
  end if
  if (.not. (c_associated(p_idx, d_idx) .and. c_associated(p_val, d_val))) then
     write(*,*) "FAILED! hipsparseConstSpVecGet did not return the device pointers it was given"
     stop 1
  end if

  ! Const dense vector
  call hipsparseCheck(hipsparseCreateConstDnVec(dnvec, m, d_val, HIP_R_64F))
  call check_created(dnvec, "hipsparseCreateConstDnVec")
  r_out = -1; vt = -1; p_val = c_null_ptr
  call hipsparseCheck(hipsparseConstDnVecGet(dnvec, r_out, p_val, vt))
  if (r_out /= m .or. vt /= HIP_R_64F .or. .not. c_associated(p_val, d_val)) then
     write(*,*) "FAILED! hipsparseConstDnVecGet returned size ", r_out, " value type ", vt
     stop 1
  end if

  ! Const dense matrix, column major
  call hipsparseCheck(hipsparseCreateConstDnMat(dnmat, m, n, m, d_val, HIP_R_64F, HIPSPARSE_ORDER_COL))
  call check_created(dnmat, "hipsparseCreateConstDnMat")
  r_out = -1; c_out = -1; ld_out = -1; vt = -1; order = -1; p_val = c_null_ptr
  call hipsparseCheck(hipsparseConstDnMatGet(dnmat, r_out, c_out, ld_out, p_val, vt, order))
  if (r_out /= m .or. c_out /= n .or. ld_out /= m .or. vt /= HIP_R_64F .or. &
      order /= HIPSPARSE_ORDER_COL .or. .not. c_associated(p_val, d_val)) then
     write(*,*) "FAILED! hipsparseConstDnMatGet returned ", r_out, c_out, ld_out, vt, order
     stop 1
  end if

  call hipsparseCheck(hipsparseDestroyDnMat(dnmat))
  call hipsparseCheck(hipsparseDestroyDnVec(dnvec))
  call hipsparseCheck(hipsparseDestroySpVec(spvec))
  call hipCheck(hipFree(d_val))
  call hipCheck(hipFree(d_idx))

  write(*,*) "PASSED!"

contains

  subroutine check_created(obj, what)
    type(c_ptr), intent(in) :: obj
    character(len=*), intent(in) :: what

    if (.not. c_associated(obj)) then
       write(*,*) "FAILED! ", what, " returned a null descriptor"
       stop 1
    end if
  end subroutine check_created

end program hipsparse_const_vec_mat_create
