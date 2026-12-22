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
! hipsparse generic API conversions and SpMV/SpMM preprocessing
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! A = [ 1 . 2 ]
!     [ . 3 . ]   in double precision, CSR and dense column-major:
!     [ 4 . 5 ]
!   SparseToDense (and its buffer size)      CSR -> dense
!   DenseToSparse (bufferSize, analysis, convert) dense -> CSR, the nonzero
!     count read back with SpMatGetSize
!   Csr2cscEx2 (and its buffer size)         CSR -> CSC
!   SpMV_preprocess, then SpMV               y = A x, x = (1, 2, 3)
!   SpMM_preprocess, then SpMM               C = A B, B = [x 2x]
! Every output is compared with the exact arrays.
!!!!!!!!!!!!!!
!
program hipsparse_generic_conversion_test
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 3, nnz = 5
  integer(c_int64_t), parameter :: m8 = 3, nnz8 = 5
  integer(c_int), parameter :: rowptr(m+1) = (/0, 2, 3, 5/), colind(nnz) = (/0, 2, 1, 0, 2/)
  complex(c_double), parameter :: vals(nnz) = (/1, 2, 3, 4, 5/)
  integer(c_int), parameter :: colptr(m+1) = (/0, 2, 3, 5/), rowind(nnz) = (/0, 2, 1, 0, 2/)
  complex(c_double), parameter :: cscvals(nnz) = (/1, 4, 3, 2, 5/)
  complex(c_double), parameter :: dense0(m*m) = (/1, 0, 4, 0, 3, 0, 2, 0, 5/)
  complex(c_double), parameter :: x0(m) = (/1, 2, 3/), b0(2*m) = (/1, 2, 3, 2, 4, 6/)
  complex(c_double), parameter :: ax(m) = (/7, 6, 19/)
  complex(c_double), parameter :: one = (1.0d0, 0.0d0), zero = (0.0d0, 0.0d0)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, matA = c_null_ptr, matD = c_null_ptr, matS = c_null_ptr
  type(c_ptr) :: vecX = c_null_ptr, vecY = c_null_ptr, matB = c_null_ptr, matC = c_null_ptr
  type(c_ptr) :: dPtr, dIdx, dVal, dDense, dSPtr, dSIdx, dSVal, dX, dY, dB, dC, dBuf
  integer(c_size_t), target :: bufSize
  integer(c_int64_t), target :: rows, cols, nz

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_generic_conversion_test' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call puti(rowptr, dPtr)
  call puti(colind, dIdx)
  call put(2, vals, dVal)
  call zeros(2, m*m, dDense)
  call hipsparseCheck(hipsparseCreateCsr(matA, m8, m8, nnz8, dPtr, dIdx, dVal, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call hipsparseCheck(hipsparseCreateDnMat(matD, m8, m8, m8, dDense, HIP_R_64F, HIPSPARSE_ORDER_COL))

  ! SparseToDense
  bufSize = 0
  call hipsparseCheck(hipsparseSparseToDense_bufferSize(handle, matA, matD, HIPSPARSE_SPARSETODENSE_ALG_DEFAULT, &
       c_loc(bufSize)))
  call alloc_buf()
  call hipsparseCheck(hipsparseSparseToDense(handle, matA, matD, HIPSPARSE_SPARSETODENSE_ALG_DEFAULT, dBuf))
  call check("SparseToDense", 2, get(2, dDense, m*m), dense0)
  call free_buf()

  ! DenseToSparse into a CSR matrix whose arrays are set once the count is known
  call hipCheck(hipMalloc(dSPtr, (m+1) * 4_c_size_t))
  call hipsparseCheck(hipsparseCreateCsr(matS, m8, m8, 0_c_int64_t, dSPtr, c_null_ptr, c_null_ptr, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  bufSize = 0
  call hipsparseCheck(hipsparseDenseToSparse_bufferSize(handle, matD, matS, HIPSPARSE_DENSETOSPARSE_ALG_DEFAULT, &
       c_loc(bufSize)))
  call alloc_buf()
  call hipsparseCheck(hipsparseDenseToSparse_analysis(handle, matD, matS, HIPSPARSE_DENSETOSPARSE_ALG_DEFAULT, dBuf))
  nz = -1
  call hipsparseCheck(hipsparseSpMatGetSize(matS, c_loc(rows), c_loc(cols), c_loc(nz)))
  if (nz /= nnz8) then
    write(*,*) "FAILED! hipsparseDenseToSparse_analysis: nnz = ", nz, " expected ", nnz8
    call exit(1)
  end if
  call hipCheck(hipMalloc(dSIdx, nnz * 4_c_size_t))
  call zeros(2, nnz, dSVal)
  call hipsparseCheck(hipsparseCsrSetPointers(matS, dSPtr, dSIdx, dSVal))
  call hipsparseCheck(hipsparseDenseToSparse_convert(handle, matD, matS, HIPSPARSE_DENSETOSPARSE_ALG_DEFAULT, dBuf))
  call checki("hipsparseDenseToSparse_convert row pointer", geti(dSPtr, m+1), rowptr)
  call checki("hipsparseDenseToSparse_convert columns", geti(dSIdx, nnz), colind)
  call check("DenseToSparse_convert values", 2, get(2, dSVal, nnz), vals)
  call free_buf()

  ! Csr2cscEx2, into the arrays of the DenseToSparse output
  call hipCheck(hipMemset(dSPtr, 0, (m+1) * 4_c_size_t))
  call hipCheck(hipMemset(dSIdx, 0, nnz * 4_c_size_t))
  call hipCheck(hipMemset(dSVal, 0, nnz * 8_c_size_t))
  bufSize = 0
  call hipsparseCheck(hipsparseCsr2cscEx2_bufferSize(handle, m, m, nnz, dVal, dPtr, dIdx, dSVal, dSPtr, dSIdx, &
       HIP_R_64F, HIPSPARSE_ACTION_NUMERIC, HIPSPARSE_INDEX_BASE_ZERO, HIPSPARSE_CSR2CSC_ALG1, c_loc(bufSize)))
  call alloc_buf()
  call hipsparseCheck(hipsparseCsr2cscEx2(handle, m, m, nnz, dVal, dPtr, dIdx, dSVal, dSPtr, dSIdx, &
       HIP_R_64F, HIPSPARSE_ACTION_NUMERIC, HIPSPARSE_INDEX_BASE_ZERO, HIPSPARSE_CSR2CSC_ALG1, dBuf))
  call checki("hipsparseCsr2cscEx2 column pointer", geti(dSPtr, m+1), colptr)
  call checki("hipsparseCsr2cscEx2 row indices", geti(dSIdx, nnz), rowind)
  call check("Csr2cscEx2 values", 2, get(2, dSVal, nnz), cscvals)
  call free_buf()

  ! SpMV with SpMV_preprocess
  call put(2, x0, dX)
  call zeros(2, m, dY)
  call hipsparseCheck(hipsparseCreateDnVec(vecX, m8, dX, HIP_R_64F))
  call hipsparseCheck(hipsparseCreateDnVec(vecY, m8, dY, HIP_R_64F))
  bufSize = 0
  call hipsparseCheck(hipsparseSpMV_bufferSize(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, hs(2, one, 1), matA, vecX, &
       hs(2, zero, 2), vecY, HIP_R_64F, HIPSPARSE_SPMV_ALG_DEFAULT, c_loc(bufSize)))
  call alloc_buf()
  call hipsparseCheck(hipsparseSpMV_preprocess(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, hs(2, one, 1), matA, vecX, &
       hs(2, zero, 2), vecY, HIP_R_64F, HIPSPARSE_SPMV_ALG_DEFAULT, dBuf))
  call hipsparseCheck(hipsparseSpMV(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, hs(2, one, 1), matA, vecX, &
       hs(2, zero, 2), vecY, HIP_R_64F, HIPSPARSE_SPMV_ALG_DEFAULT, dBuf))
  call check("SpMV after SpMV_preprocess", 2, get(2, dY, m), ax)
  call free_buf()

  ! SpMM with SpMM_preprocess
  call put(2, b0, dB)
  call zeros(2, 2*m, dC)
  call hipsparseCheck(hipsparseCreateDnMat(matB, m8, 2_c_int64_t, m8, dB, HIP_R_64F, HIPSPARSE_ORDER_COL))
  call hipsparseCheck(hipsparseCreateDnMat(matC, m8, 2_c_int64_t, m8, dC, HIP_R_64F, HIPSPARSE_ORDER_COL))
  bufSize = 0
  call hipsparseCheck(hipsparseSpMM_bufferSize(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
       HIPSPARSE_OPERATION_NON_TRANSPOSE, hs(2, one, 1), matA, matB, hs(2, zero, 2), matC, HIP_R_64F, &
       HIPSPARSE_SPMM_ALG_DEFAULT, c_loc(bufSize)))
  call alloc_buf()
  call hipsparseCheck(hipsparseSpMM_preprocess(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
       HIPSPARSE_OPERATION_NON_TRANSPOSE, hs(2, one, 1), matA, matB, hs(2, zero, 2), matC, HIP_R_64F, &
       HIPSPARSE_SPMM_ALG_DEFAULT, dBuf))
  call hipsparseCheck(hipsparseSpMM(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
       HIPSPARSE_OPERATION_NON_TRANSPOSE, hs(2, one, 1), matA, matB, hs(2, zero, 2), matC, HIP_R_64F, &
       HIPSPARSE_SPMM_ALG_DEFAULT, dBuf))
  call check("SpMM after SpMM_preprocess", 2, get(2, dC, 2*m), (/ax, 2 * ax/))
  call free_buf()

  call hipsparseCheck(hipsparseDestroyDnMat(matB))
  call hipsparseCheck(hipsparseDestroyDnMat(matC))
  call hipsparseCheck(hipsparseDestroyDnVec(vecX))
  call hipsparseCheck(hipsparseDestroyDnVec(vecY))
  call hipsparseCheck(hipsparseDestroySpMat(matS))
  call hipsparseCheck(hipsparseDestroyDnMat(matD))
  call hipsparseCheck(hipsparseDestroySpMat(matA))
  call hipsparseCheck(hipsparseDestroy(handle))
  call hipCheck(hipFree(dPtr))
  call hipCheck(hipFree(dIdx))
  call hipCheck(hipFree(dVal))
  call hipCheck(hipFree(dDense))
  call hipCheck(hipFree(dSPtr))
  call hipCheck(hipFree(dSIdx))
  call hipCheck(hipFree(dSVal))
  call hipCheck(hipFree(dX))
  call hipCheck(hipFree(dY))
  call hipCheck(hipFree(dB))
  call hipCheck(hipFree(dC))
  write(*,*) "PASSED!"

contains

  ! dBuf of bufSize bytes, null when the size is 0.
  subroutine alloc_buf()
    dBuf = c_null_ptr
    if (bufSize > 0) call hipCheck(hipMalloc(dBuf, bufSize))
  end subroutine alloc_buf

  subroutine free_buf()
    if (c_associated(dBuf)) call hipCheck(hipFree(dBuf))
    dBuf = c_null_ptr
  end subroutine free_buf

  ! Bytes of one value of precision p (1 = s, 2 = d, 3 = c, 4 = z).
  integer(c_size_t) function esz(p)
    integer, intent(in) :: p
    integer(c_size_t), parameter :: sizes(4) = (/4_c_size_t, 8_c_size_t, 8_c_size_t, 16_c_size_t/)
    esz = sizes(p)
  end function esz

  ! The precision letter, for the messages.
  character(len=1) function pname(p)
    integer, intent(in) :: p
    character(len=4), parameter :: letters = "SDCZ"
    pname = letters(p:p)
  end function pname

  ! v as seen in precision p: the imaginary parts are dropped for s and d.
  function cast(p, v) result(w)
    integer, intent(in) :: p
    complex(c_double), intent(in) :: v(:)
    complex(c_double) :: w(size(v))
    if (p <= 2) then
      w = cmplx(real(v, c_double), 0.0d0, c_double)
    else
      w = v
    end if
  end function cast

  ! Copy v, in precision p, to the device buffer d (already allocated).
  subroutine upd(p, v, d)
    integer, intent(in) :: p
    complex(c_double), intent(in) :: v(:)
    type(c_ptr), intent(in) :: d
    real(c_float), allocatable, target :: s(:)
    real(c_double), allocatable, target :: r(:)
    complex(c_float_complex), allocatable, target :: c(:)
    complex(c_double_complex), allocatable, target :: z(:)
    integer(c_size_t) :: nb
    nb = size(v) * esz(p)
    select case (p)
    case (1)
      allocate(s(size(v)))
      s = real(v, c_float)
      call hipCheck(hipMemcpy(d, c_loc(s(1)), nb, hipMemcpyHostToDevice))
    case (2)
      allocate(r(size(v)))
      r = real(v, c_double)
      call hipCheck(hipMemcpy(d, c_loc(r(1)), nb, hipMemcpyHostToDevice))
    case (3)
      allocate(c(size(v)))
      c = cmplx(v, kind=c_float_complex)
      call hipCheck(hipMemcpy(d, c_loc(c(1)), nb, hipMemcpyHostToDevice))
    case default
      allocate(z(size(v)))
      z = v
      call hipCheck(hipMemcpy(d, c_loc(z(1)), nb, hipMemcpyHostToDevice))
    end select
  end subroutine upd

  ! Allocate d for size(v) values of precision p and copy v to it.
  subroutine put(p, v, d)
    integer, intent(in) :: p
    complex(c_double), intent(in) :: v(:)
    type(c_ptr), intent(out) :: d
    call hipCheck(hipMalloc(d, size(v) * esz(p)))
    call upd(p, v, d)
  end subroutine put

  ! Allocate d for n values of precision p, all zero.
  subroutine zeros(p, n, d)
    integer, intent(in) :: p, n
    type(c_ptr), intent(out) :: d
    call hipCheck(hipMalloc(d, n * esz(p)))
    call hipCheck(hipMemset(d, 0, n * esz(p)))
  end subroutine zeros

  ! The n values of precision p in the device buffer d.
  function get(p, d, n) result(v)
    integer, intent(in) :: p, n
    type(c_ptr), intent(in) :: d
    complex(c_double) :: v(n)
    real(c_float), target :: s(n)
    real(c_double), target :: r(n)
    complex(c_float_complex), target :: c(n)
    complex(c_double_complex), target :: z(n)
    integer(c_size_t) :: nb
    nb = n * esz(p)
    call hipCheck(hipDeviceSynchronize())
    select case (p)
    case (1)
      call hipCheck(hipMemcpy(c_loc(s(1)), d, nb, hipMemcpyDeviceToHost))
      v = cmplx(s, 0.0, c_double)
    case (2)
      call hipCheck(hipMemcpy(c_loc(r(1)), d, nb, hipMemcpyDeviceToHost))
      v = cmplx(r, 0.0d0, c_double)
    case (3)
      call hipCheck(hipMemcpy(c_loc(c(1)), d, nb, hipMemcpyDeviceToHost))
      v = cmplx(c, kind=c_double)
    case default
      call hipCheck(hipMemcpy(c_loc(z(1)), d, nb, hipMemcpyDeviceToHost))
      v = z
    end select
  end function get

  ! Allocate d for the integers v and copy them to it.
  subroutine puti(v, d)
    integer(c_int), intent(in) :: v(:)
    type(c_ptr), intent(out) :: d
    integer(c_int), allocatable, target :: t(:)
    allocate(t(size(v)))
    t = v
    call hipCheck(hipMalloc(d, size(v) * 4_c_size_t))
    call hipCheck(hipMemcpy(d, c_loc(t(1)), size(v) * 4_c_size_t, hipMemcpyHostToDevice))
  end subroutine puti

  ! The n integers in the device buffer d.
  function geti(d, n) result(v)
    type(c_ptr), intent(in) :: d
    integer, intent(in) :: n
    integer(c_int) :: v(n)
    integer(c_int), target :: t(n)
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(t(1)), d, n * 4_c_size_t, hipMemcpyDeviceToHost))
    v = t
  end function geti

  ! A host scalar of precision p holding v, in slot k of the scalar store.
  type(c_ptr) function hs(p, v, k)
    integer, intent(in) :: p, k
    complex(c_double), intent(in) :: v
    select case (p)
    case (1)
      hs_s(k) = real(v, c_float)
      hs = c_loc(hs_s(k))
    case (2)
      hs_d(k) = real(v, c_double)
      hs = c_loc(hs_d(k))
    case (3)
      hs_c(k) = cmplx(v, kind=c_float_complex)
      hs = c_loc(hs_c(k))
    case default
      hs_z(k) = v
      hs = c_loc(hs_z(k))
    end select
  end function hs

  ! The host scalar of precision p in slot k of the scalar store.
  complex(c_double) function rs(p, k)
    integer, intent(in) :: p, k
    select case (p)
    case (1)
      rs = cmplx(hs_s(k), 0.0, c_double)
    case (2)
      rs = cmplx(hs_d(k), 0.0d0, c_double)
    case (3)
      rs = cmplx(hs_c(k), kind=c_double)
    case default
      rs = hs_z(k)
    end select
  end function rs

  ! Compare got with expect, with a tolerance fitting precision p.
  subroutine check(what, p, got, expect)
    character(len=*), intent(in) :: what
    integer, intent(in) :: p
    complex(c_double), intent(in) :: got(:), expect(:)
    integer :: i
    real(c_double) :: t
    t = 1.0d-10
    if (p == 1 .or. p == 3) t = 1.0d-4
    do i = 1, size(expect)
      if (abs(got(i) - expect(i)) > t * max(1.0d0, abs(expect(i)))) then
        write(*,*) "FAILED! hipsparse", pname(p), what, " entry ", i, " = ", got(i), " expected ", expect(i)
        call exit(1)
      end if
    end do
  end subroutine check

  ! Compare integer arrays.
  subroutine checki(what, got, expect)
    character(len=*), intent(in) :: what
    integer(c_int), intent(in) :: got(:), expect(:)
    if (any(got /= expect)) then
      write(*,*) "FAILED! ", what, " = ", got, " expected ", expect
      call exit(1)
    end if
  end subroutine checki

  ! Copy the integers v to the device buffer d (already allocated).
  subroutine iupd(v, d)
    integer(c_int), intent(in) :: v(:)
    type(c_ptr), intent(in) :: d
    integer(c_int), allocatable, target :: t(:)
    allocate(t(size(v)))
    t = v
    call hipCheck(hipMemcpy(d, c_loc(t(1)), size(v) * 4_c_size_t, hipMemcpyHostToDevice))
  end subroutine iupd
end program hipsparse_generic_conversion_test
