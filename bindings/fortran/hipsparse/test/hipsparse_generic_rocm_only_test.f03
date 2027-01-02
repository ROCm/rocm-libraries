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
! hipsparse generic SpGEAM and SpSM_solve_ex (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! In double precision:
!   SpGEAM (bufferSize, nnz, SpGEAM): C = 2 A + 3 B with
!     A = [ 1 . 2 / . 3 . / 4 . 5 ] and B = [ . 1 . / 2 . . / . . 1 ],
!     7 nonzeros (read with SpMatGetSize), compared with the exact CSR
!   SpSM_solve_ex (after SpSM_bufferSize and SpSM_analysis): L C = B for the
!     lower triangular L = [ 2 . . / 1 3 . / 4 5 6 ] and B = L Y with
!     Y = [ 1 4 / 2 5 / 3 6 ], must return Y
!!!!!!!!!!!!!!
!
program hipsparse_generic_rocm_only_test
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 3, nnzA = 5, nnzB = 3, nnzC = 7, nnzL = 6
  integer(c_int64_t), parameter :: m8 = 3
  integer(c_int), parameter :: aptr(m+1) = (/0, 2, 3, 5/), aind(nnzA) = (/0, 2, 1, 0, 2/)
  complex(c_double), parameter :: aval(nnzA) = (/1, 2, 3, 4, 5/)
  integer(c_int), parameter :: bptr(m+1) = (/0, 1, 2, 3/), bind_(nnzB) = (/1, 0, 2/)
  complex(c_double), parameter :: bval(nnzB) = (/1, 2, 1/)
  integer(c_int), parameter :: cptr(m+1) = (/0, 3, 5, 7/), cind(nnzC) = (/0, 1, 2, 0, 1, 0, 2/)
  complex(c_double), parameter :: cval(nnzC) = (/2, 3, 4, 6, 6, 8, 13/)
  integer(c_int), parameter :: lptr(m+1) = (/0, 1, 3, 6/), lind(nnzL) = (/0, 0, 1, 0, 1, 2/)
  complex(c_double), parameter :: lval(nnzL) = (/2, 1, 3, 4, 5, 6/)
  complex(c_double), parameter :: y0(2*m) = (/1, 2, 3, 4, 5, 6/)
  complex(c_double), parameter :: one = (1.0d0, 0.0d0), two = (2.0d0, 0.0d0), three = (3.0d0, 0.0d0)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, matA = c_null_ptr, matB = c_null_ptr, matC = c_null_ptr
  type(c_ptr) :: descr = c_null_ptr, matL = c_null_ptr, matX = c_null_ptr, matY = c_null_ptr
  type(c_ptr) :: dAPtr, dAIdx, dAVal, dBPtr, dBIdx, dBVal, dCPtr, dCIdx, dCVal, dBuf
  type(c_ptr) :: dLPtr, dLIdx, dLVal, dX, dY
  integer(c_size_t), target :: bufSize
  integer(c_int64_t), target :: rows, cols, nz
  integer(c_int), target :: fill = HIPSPARSE_FILL_MODE_LOWER, diag = HIPSPARSE_DIAG_TYPE_NON_UNIT
  complex(c_double) :: lmat(m,m), y(m,2), b(m,2)

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_generic_rocm_only_test' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))

  ! SpGEAM
  call puti(aptr, dAPtr)
  call puti(aind, dAIdx)
  call put(2, aval, dAVal)
  call puti(bptr, dBPtr)
  call puti(bind_, dBIdx)
  call put(2, bval, dBVal)
  call hipCheck(hipMalloc(dCPtr, (m+1) * 4_c_size_t))
  call hipsparseCheck(hipsparseCreateCsr(matA, m8, m8, int(nnzA, c_int64_t), dAPtr, dAIdx, dAVal, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call hipsparseCheck(hipsparseCreateCsr(matB, m8, m8, int(nnzB, c_int64_t), dBPtr, dBIdx, dBVal, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call hipsparseCheck(hipsparseCreateCsr(matC, m8, m8, 0_c_int64_t, dCPtr, c_null_ptr, c_null_ptr, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call hipsparseCheck(hipsparseSpGEAM_createDescr(descr))
  bufSize = 0
  call hipsparseCheck(hipsparseSpGEAM_bufferSize(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
       HIPSPARSE_OPERATION_NON_TRANSPOSE, hs(2, two, 1), matA, hs(2, three, 2), matB, matC, HIP_R_64F, &
       HIPSPARSE_SPGEAM_ALG1, descr, c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call hipsparseCheck(hipsparseSpGEAM_nnz(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
       HIPSPARSE_OPERATION_NON_TRANSPOSE, hs(2, two, 1), matA, hs(2, three, 2), matB, matC, HIP_R_64F, &
       HIPSPARSE_SPGEAM_ALG1, descr, dBuf))
  nz = -1
  call hipsparseCheck(hipsparseSpMatGetSize(matC, c_loc(rows), c_loc(cols), c_loc(nz)))
  if (nz /= nnzC) then
    write(*,*) "FAILED! hipsparseSpGEAM_nnz: nnz = ", nz, " expected ", nnzC
    call exit(1)
  end if
  call hipCheck(hipMalloc(dCIdx, nnzC * 4_c_size_t))
  call zeros(2, nnzC, dCVal)
  call hipsparseCheck(hipsparseCsrSetPointers(matC, dCPtr, dCIdx, dCVal))
  call hipsparseCheck(hipsparseSpGEAM(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
       HIPSPARSE_OPERATION_NON_TRANSPOSE, hs(2, two, 1), matA, hs(2, three, 2), matB, matC, HIP_R_64F, &
       HIPSPARSE_SPGEAM_ALG1, descr, dBuf))
  call checki("hipsparseSpGEAM row pointer", geti(dCPtr, m+1), cptr)
  call checki("hipsparseSpGEAM columns", geti(dCIdx, nnzC), cind)
  call check("SpGEAM values", 2, get(2, dCVal, nnzC), cval)
  call hipCheck(hipFree(dBuf))
  call hipsparseCheck(hipsparseSpGEAM_destroyDescr(descr))
  call hipsparseCheck(hipsparseDestroySpMat(matA))
  call hipsparseCheck(hipsparseDestroySpMat(matB))
  call hipsparseCheck(hipsparseDestroySpMat(matC))

  ! SpSM_solve_ex
  lmat = (0.0d0, 0.0d0)
  lmat(1,1) = 2
  lmat(2,1) = 1
  lmat(2,2) = 3
  lmat(3,1) = 4
  lmat(3,2) = 5
  lmat(3,3) = 6
  y = reshape(y0, (/m, 2/))
  b = matmul(lmat, y)
  call puti(lptr, dLPtr)
  call puti(lind, dLIdx)
  call put(2, lval, dLVal)
  call put(2, reshape(b, (/2*m/)), dX)
  call zeros(2, 2*m, dY)
  call hipsparseCheck(hipsparseCreateCsr(matL, m8, m8, int(nnzL, c_int64_t), dLPtr, dLIdx, dLVal, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call hipsparseCheck(hipsparseSpMatSetAttribute(matL, HIPSPARSE_SPMAT_FILL_MODE, c_loc(fill), 4_c_size_t))
  call hipsparseCheck(hipsparseSpMatSetAttribute(matL, HIPSPARSE_SPMAT_DIAG_TYPE, c_loc(diag), 4_c_size_t))
  call hipsparseCheck(hipsparseCreateDnMat(matX, m8, 2_c_int64_t, m8, dX, HIP_R_64F, HIPSPARSE_ORDER_COL))
  call hipsparseCheck(hipsparseCreateDnMat(matY, m8, 2_c_int64_t, m8, dY, HIP_R_64F, HIPSPARSE_ORDER_COL))
  call hipsparseCheck(hipsparseSpSM_createDescr(descr))
  bufSize = 0
  call hipsparseCheck(hipsparseSpSM_bufferSize(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
       HIPSPARSE_OPERATION_NON_TRANSPOSE, hs(2, one, 3), matL, matX, matY, HIP_R_64F, HIPSPARSE_SPSM_ALG_DEFAULT, &
       descr, c_loc(bufSize)))
  call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
  call hipsparseCheck(hipsparseSpSM_analysis(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
       HIPSPARSE_OPERATION_NON_TRANSPOSE, hs(2, one, 3), matL, matX, matY, HIP_R_64F, HIPSPARSE_SPSM_ALG_DEFAULT, &
       descr, dBuf))
  call hipsparseCheck(hipsparseSpSM_solve_ex(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
       HIPSPARSE_OPERATION_NON_TRANSPOSE, hs(2, one, 3), matL, matX, matY, HIP_R_64F, HIPSPARSE_SPSM_ALG_DEFAULT, &
       descr))
  call check("SpSM_solve_ex C", 2, get(2, dY, 2*m), y0)
  call hipsparseCheck(hipsparseSpSM_destroyDescr(descr))
  call hipsparseCheck(hipsparseDestroySpMat(matL))
  call hipsparseCheck(hipsparseDestroyDnMat(matX))
  call hipsparseCheck(hipsparseDestroyDnMat(matY))
  call hipsparseCheck(hipsparseDestroy(handle))

  call hipCheck(hipFree(dBuf))
  call hipCheck(hipFree(dAPtr))
  call hipCheck(hipFree(dAIdx))
  call hipCheck(hipFree(dAVal))
  call hipCheck(hipFree(dBPtr))
  call hipCheck(hipFree(dBIdx))
  call hipCheck(hipFree(dBVal))
  call hipCheck(hipFree(dCPtr))
  call hipCheck(hipFree(dCIdx))
  call hipCheck(hipFree(dCVal))
  call hipCheck(hipFree(dLPtr))
  call hipCheck(hipFree(dLIdx))
  call hipCheck(hipFree(dLVal))
  call hipCheck(hipFree(dX))
  call hipCheck(hipFree(dY))
  write(*,*) "PASSED!"

contains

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
end program hipsparse_generic_rocm_only_test
