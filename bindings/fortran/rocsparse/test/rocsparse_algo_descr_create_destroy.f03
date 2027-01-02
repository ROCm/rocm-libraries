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
! rocSPARSE algorithm descriptor creation (Fortran 2003)
!
! Creates and destroys the descriptors of the generic algorithms: spmv,
! spgeam, sptrsv (both the plain and the handle based API), sptrsm, spic0 and
! spilu0, plus the sparse_to_sparse and extract descriptors, which are built
! from a source and a target matrix (a 4x4 diagonal CSR matrix, converted to
! COO for sparse_to_sparse and extracted into a second CSR descriptor). Every
! create must succeed and return a non-null descriptor. The handle based ones
! are called once without and once with the optional error descriptor, which
! must stay unset on success. Last, rocsparse_create_identity_permutation must
! write 0,1,...,n-1 into a device array.
!!!!!!!!!!!!!!

program rocsparse_algo_descr_create_destroy

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int64_t), parameter :: n = 4, nnz = 4
  integer(c_int), parameter :: np = 7

  ! The first entries of 0..15 serve as the CSR pointer array and the indices.
  integer(c_int), target :: h_int(16)
  real(c_double), target :: h_val(16)
  integer(c_int), target :: h_perm(np)

  type(c_ptr) :: d_int = c_null_ptr, d_val = c_null_ptr, d_perm = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr, err = c_null_ptr
  type(c_ptr) :: matA = c_null_ptr, matB = c_null_ptr, matC = c_null_ptr
  type(c_ptr) :: s2s = c_null_ptr, extr = c_null_ptr
  type(c_ptr) :: spmv = c_null_ptr, spgeam = c_null_ptr, sptrsm = c_null_ptr
  type(c_ptr) :: sptrsv = c_null_ptr, sptrsv_h = c_null_ptr, sptrsv_e = c_null_ptr
  type(c_ptr) :: spic0 = c_null_ptr, spic0_e = c_null_ptr
  type(c_ptr) :: spilu0 = c_null_ptr, spilu0_e = c_null_ptr
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_algo_descr_create_destroy' (Fortran 2003 interfaces) - "

  h_int = (/(i, i = 0, 15)/)
  h_val = 1.0d0

  call hipCheck(hipMalloc(d_int, int(16*4, c_size_t)))
  call hipCheck(hipMalloc(d_val, int(16*8, c_size_t)))
  call hipCheck(hipMemcpy(d_int, c_loc(h_int(1)), int(16*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_val, c_loc(h_val(1)), int(16*8, c_size_t), hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))

  ! Source and target matrices for sparse_to_sparse and extract.
  call rocsparseCheck(rocsparse_create_csr_descr(matA, n, n, nnz, d_int, d_int, d_val, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_coo_descr(matB, n, n, nnz, d_int, d_int, d_val, &
       rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_csr_descr(matC, n, n, nnz, d_int, d_int, d_val, &
       rocsparse_indextype_i32, rocsparse_indextype_i32, rocsparse_index_base_zero, rocsparse_datatype_f64_r))

  call rocsparseCheck(rocsparse_create_sparse_to_sparse_descr(s2s, matA, matB, rocsparse_sparse_to_sparse_alg_default))
  call check_not_null(s2s, "rocsparse_create_sparse_to_sparse_descr")

  ! Extract needs the same format and storage mode on both sides.
  call rocsparseCheck(rocsparse_create_extract_descr(extr, matA, matC, rocsparse_extract_alg_default))
  call check_not_null(extr, "rocsparse_create_extract_descr")

  call rocsparseCheck(rocsparse_create_spmv_descr(spmv))
  call check_not_null(spmv, "rocsparse_create_spmv_descr")
  call rocsparseCheck(rocsparse_create_spgeam_descr(spgeam))
  call check_not_null(spgeam, "rocsparse_create_spgeam_descr")
  call rocsparseCheck(rocsparse_create_sptrsv_descr(sptrsv))
  call check_not_null(sptrsv, "rocsparse_create_sptrsv_descr")
  call rocsparseCheck(rocsparse_create_sptrsm_descr(sptrsm))
  call check_not_null(sptrsm, "rocsparse_create_sptrsm_descr")

  ! Handle based API, without the optional error descriptor.
  call rocsparseCheck(rocsparse_sptrsv_descr_create(handle, sptrsv_h))
  call check_not_null(sptrsv_h, "rocsparse_sptrsv_descr_create")
  call rocsparseCheck(rocsparse_spic0_descr_create(handle, spic0))
  call check_not_null(spic0, "rocsparse_spic0_descr_create")
  call rocsparseCheck(rocsparse_spilu0_descr_create(handle, spilu0))
  call check_not_null(spilu0, "rocsparse_spilu0_descr_create")

  ! And with it.
  call rocsparseCheck(rocsparse_sptrsv_descr_create(handle, sptrsv_e, err))
  call check_not_null(sptrsv_e, "rocsparse_sptrsv_descr_create with p_error")
  call check_no_error("rocsparse_sptrsv_descr_create")
  call rocsparseCheck(rocsparse_spic0_descr_create(handle, spic0_e, err))
  call check_not_null(spic0_e, "rocsparse_spic0_descr_create with p_error")
  call check_no_error("rocsparse_spic0_descr_create")
  call rocsparseCheck(rocsparse_spilu0_descr_create(handle, spilu0_e, err))
  call check_not_null(spilu0_e, "rocsparse_spilu0_descr_create with p_error")
  call check_no_error("rocsparse_spilu0_descr_create")

  call rocsparseCheck(rocsparse_spilu0_descr_destroy(handle, spilu0_e, err))
  call check_no_error("rocsparse_spilu0_descr_destroy")
  call rocsparseCheck(rocsparse_spic0_descr_destroy(handle, spic0_e, err))
  call check_no_error("rocsparse_spic0_descr_destroy")
  call rocsparseCheck(rocsparse_sptrsv_descr_destroy(handle, sptrsv_e, err))
  call check_no_error("rocsparse_sptrsv_descr_destroy")
  call rocsparseCheck(rocsparse_spilu0_descr_destroy(handle, spilu0))
  call rocsparseCheck(rocsparse_spic0_descr_destroy(handle, spic0))
  call rocsparseCheck(rocsparse_sptrsv_descr_destroy(handle, sptrsv_h))

  call rocsparseCheck(rocsparse_destroy_sptrsm_descr(sptrsm))
  call rocsparseCheck(rocsparse_destroy_sptrsv_descr(sptrsv))
  call rocsparseCheck(rocsparse_destroy_spgeam_descr(spgeam))
  call rocsparseCheck(rocsparse_destroy_spmv_descr(spmv))
  call rocsparseCheck(rocsparse_destroy_extract_descr(extr))
  call rocsparseCheck(rocsparse_destroy_sparse_to_sparse_descr(s2s))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matC))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matB))
  call rocsparseCheck(rocsparse_destroy_spmat_descr(matA))

  ! Identity permutation of size np on the device.
  call hipCheck(hipMalloc(d_perm, int(np*4, c_size_t)))
  call rocsparseCheck(rocsparse_create_identity_permutation(handle, np, d_perm))
  h_perm = -1
  call hipCheck(hipMemcpy(c_loc(h_perm(1)), d_perm, int(np*4, c_size_t), hipMemcpyDeviceToHost))
  do i = 1, np
    if (h_perm(i) /= i - 1) then
      write(*,*) "FAILED! rocsparse_create_identity_permutation: p(", i, ") = ", h_perm(i), " expected ", i - 1
      call exit(1)
    end if
  end do
  call hipCheck(hipFree(d_perm))

  call rocsparseCheck(rocsparse_destroy_handle(handle))

  call hipCheck(hipFree(d_val))
  call hipCheck(hipFree(d_int))

  write(*,*) "PASSED!"

contains

  subroutine check_not_null(descr, what)
    type(c_ptr), intent(in) :: descr
    character(*), intent(in) :: what

    if (.not. c_associated(descr)) then
      write(*,*) "FAILED! ", what, " returned a null descriptor"
      call exit(1)
    end if
  end subroutine check_not_null

  ! A successful call must leave the error descriptor unset.
  subroutine check_no_error(what)
    character(*), intent(in) :: what

    if (c_associated(err)) then
      write(*,*) "FAILED! ", what, " set p_error on success"
      call exit(1)
    end if
  end subroutine check_no_error

end program rocsparse_algo_descr_create_destroy
