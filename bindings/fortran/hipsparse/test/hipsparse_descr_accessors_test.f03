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
! hipsparse descriptor getters and setters (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! Every getter must return what the descriptor was built or set with:
!   matrix descriptor: GetMatType, GetMatFillMode, GetMatDiagType, GetMatIndexBase
!   CSR: CsrSetPointers, CsrSetStridedBatch, SpMatGetStridedBatch,
!        SpMatGetValues, SpMatSetValues, SpMatGetAttribute, ConstCsrGet,
!        ConstSpMatGetValues
!   COO: CooSetPointers, CooSetStridedBatch, ConstCooGet
!   CSC: CscGet, CscSetPointers, ConstCscGet
!   Blocked ELL: BlockedEllGet, ConstBlockedEllGet
!   dense matrix: DnMatGet, DnMatGetValues, DnMatSetValues,
!        DnMatSetStridedBatch, DnMatGetStridedBatch, ConstDnMatGetValues
! The matrix is the 4x4 diagonal diag(1, 2, 3, 4), stored in two copies so the
! setters can swap the buffers.
!!!!!!!!!!!!!!
!
program hipsparse_descr_accessors_test
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int64_t), parameter :: n = 4, nnz = 4, bs = 1, ellc = 2
  integer(c_int), parameter :: rowptr(5) = (/0, 1, 2, 3, 4/), ind(4) = (/0, 1, 2, 3/)
  ! Blocked ELL column indices: 1x1 blocks, two per row (the diagonal, then a padding -1)
  integer(c_int), parameter :: ellind(8) = (/0, -1, 1, -1, 2, -1, 3, -1/)
  complex(c_double), parameter :: vals(8) = (/1, 0, 0, 2, 3, 0, 0, 4/)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: descr = c_null_ptr, A = c_null_ptr, B = c_null_ptr
  type(c_ptr) :: dPtr, dInd, dVal, dPtr2, dInd2, dVal2, dDense, dDense2, dEll
  type(c_ptr) :: p1, p2, p3
  integer(c_int64_t), target :: rows, cols, nz, ld, stride
  integer(c_int), target :: t1, t2, base, vt, order, cnt, fill

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_descr_accessors_test' (Fortran 2003 interfaces) - "
  call puti(rowptr, dPtr)
  call puti(ind, dInd)
  call put(2, vals, dVal)
  call puti(rowptr, dPtr2)
  call puti(ind, dInd2)
  call puti(ellind, dEll)
  call put(2, vals, dVal2)
  call put(2, vals(1:4), dDense)
  call put(2, vals(1:4), dDense2)

  ! Matrix descriptor
  call hipsparseCheck(hipsparseCreateMatDescr(descr))
  call hipsparseCheck(hipsparseSetMatType(descr, HIPSPARSE_MATRIX_TYPE_TRIANGULAR))
  call hipsparseCheck(hipsparseSetMatFillMode(descr, HIPSPARSE_FILL_MODE_UPPER))
  call hipsparseCheck(hipsparseSetMatDiagType(descr, HIPSPARSE_DIAG_TYPE_UNIT))
  call hipsparseCheck(hipsparseSetMatIndexBase(descr, HIPSPARSE_INDEX_BASE_ONE))
  call ieq("hipsparseGetMatType", hipsparseGetMatType(descr), HIPSPARSE_MATRIX_TYPE_TRIANGULAR)
  call ieq("hipsparseGetMatFillMode", hipsparseGetMatFillMode(descr), HIPSPARSE_FILL_MODE_UPPER)
  call ieq("hipsparseGetMatDiagType", hipsparseGetMatDiagType(descr), HIPSPARSE_DIAG_TYPE_UNIT)
  call ieq("hipsparseGetMatIndexBase", hipsparseGetMatIndexBase(descr), HIPSPARSE_INDEX_BASE_ONE)
  call hipsparseCheck(hipsparseDestroyMatDescr(descr))

  ! CSR
  call hipsparseCheck(hipsparseCreateCsr(A, n, n, nnz, dPtr, dInd, dVal, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call hipsparseCheck(hipsparseCsrSetPointers(A, dPtr2, dInd2, dVal2))
  p1 = c_null_ptr
  p2 = c_null_ptr
  p3 = c_null_ptr
  call hipsparseCheck(hipsparseCsrGet(A, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, p3, &
       c_loc(t1), c_loc(t2), c_loc(base), c_loc(vt)))
  call same("hipsparseCsrSetPointers row offsets", p1, dPtr2)
  call same("hipsparseCsrSetPointers columns", p2, dInd2)
  call same("hipsparseCsrSetPointers values", p3, dVal2)
  call hipsparseCheck(hipsparseSpMatSetValues(A, dVal))
  p1 = c_null_ptr
  call hipsparseCheck(hipsparseSpMatGetValues(A, p1))
  call same("hipsparseSpMatSetValues/GetValues", p1, dVal)
  call hipsparseCheck(hipsparseCsrSetStridedBatch(A, 2, 5_c_int64_t, 4_c_int64_t))
  cnt = -1
  call hipsparseCheck(hipsparseSpMatGetStridedBatch(A, c_loc(cnt)))
  call ieq("hipsparseCsrSetStridedBatch/SpMatGetStridedBatch", cnt, 2)
  fill = HIPSPARSE_FILL_MODE_UPPER
  call hipsparseCheck(hipsparseSpMatSetAttribute(A, HIPSPARSE_SPMAT_FILL_MODE, c_loc(fill), 4_c_size_t))
  fill = -1
  call hipsparseCheck(hipsparseSpMatGetAttribute(A, HIPSPARSE_SPMAT_FILL_MODE, c_loc(fill), 4_c_size_t))
  call ieq("hipsparseSpMatGetAttribute", fill, HIPSPARSE_FILL_MODE_UPPER)
  call hipsparseCheck(hipsparseDestroySpMat(A))

  ! Const CSR
  call hipsparseCheck(hipsparseCreateConstCsr(A, n, n, nnz, dPtr, dInd, dVal, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call clear()
  call hipsparseCheck(hipsparseConstCsrGet(A, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, p3, &
       c_loc(t1), c_loc(t2), c_loc(base), c_loc(vt)))
  call sparse_ok("hipsparseConstCsrGet", n, nnz, dPtr, dInd, dVal, HIPSPARSE_INDEX_32I)
  p1 = c_null_ptr
  call hipsparseCheck(hipsparseConstSpMatGetValues(A, p1))
  call same("hipsparseConstSpMatGetValues", p1, dVal)
  call hipsparseCheck(hipsparseDestroySpMat(A))

  ! COO
  call hipsparseCheck(hipsparseCreateCoo(A, n, n, nnz, dInd, dInd, dVal, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call hipsparseCheck(hipsparseCooSetPointers(A, dInd2, dPtr2, dVal2))
  call clear()
  call hipsparseCheck(hipsparseCooGet(A, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, p3, &
       c_loc(t1), c_loc(base), c_loc(vt)))
  call same("hipsparseCooSetPointers rows", p1, dInd2)
  call same("hipsparseCooSetPointers columns", p2, dPtr2)
  call same("hipsparseCooSetPointers values", p3, dVal2)
  call hipsparseCheck(hipsparseCooSetStridedBatch(A, 3, 4_c_int64_t))
  cnt = -1
  call hipsparseCheck(hipsparseSpMatGetStridedBatch(A, c_loc(cnt)))
  call ieq("hipsparseCooSetStridedBatch/SpMatGetStridedBatch", cnt, 3)
  call hipsparseCheck(hipsparseDestroySpMat(A))

  ! Const COO
  call hipsparseCheck(hipsparseCreateConstCoo(A, n, n, nnz, dInd, dInd2, dVal, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call clear()
  call hipsparseCheck(hipsparseConstCooGet(A, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, p3, &
       c_loc(t1), c_loc(base), c_loc(vt)))
  t2 = HIPSPARSE_INDEX_32I
  call sparse_ok("hipsparseConstCooGet", n, nnz, dInd, dInd2, dVal, HIPSPARSE_INDEX_32I)
  call hipsparseCheck(hipsparseDestroySpMat(A))

  ! CSC
  call hipsparseCheck(hipsparseCreateCsc(A, n, n, nnz, dPtr, dInd, dVal, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call clear()
  call hipsparseCheck(hipsparseCscGet(A, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, p3, &
       c_loc(t1), c_loc(t2), c_loc(base), c_loc(vt)))
  call sparse_ok("hipsparseCscGet", n, nnz, dPtr, dInd, dVal, HIPSPARSE_INDEX_32I)
  call hipsparseCheck(hipsparseCscSetPointers(A, dPtr2, dInd2, dVal2))
  call clear()
  call hipsparseCheck(hipsparseCscGet(A, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, p3, &
       c_loc(t1), c_loc(t2), c_loc(base), c_loc(vt)))
  call sparse_ok("hipsparseCscSetPointers", n, nnz, dPtr2, dInd2, dVal2, HIPSPARSE_INDEX_32I)
  call hipsparseCheck(hipsparseDestroySpMat(A))

  ! Const CSC
  call hipsparseCheck(hipsparseCreateConstCsc(A, n, n, nnz, dPtr, dInd, dVal, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call clear()
  call hipsparseCheck(hipsparseConstCscGet(A, c_loc(rows), c_loc(cols), c_loc(nz), p1, p2, p3, &
       c_loc(t1), c_loc(t2), c_loc(base), c_loc(vt)))
  call sparse_ok("hipsparseConstCscGet", n, nnz, dPtr, dInd, dVal, HIPSPARSE_INDEX_32I)
  call hipsparseCheck(hipsparseDestroySpMat(A))

  ! Blocked ELL: 1x1 blocks, ellCols = 2 (distinct, so a swap of the two is caught); the
  ! values are the 8 entries of dVal, row by row
  call hipsparseCheck(hipsparseCreateBlockedEll(A, n, n, bs, ellc, dEll, dVal, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call clear()
  call hipsparseCheck(hipsparseBlockedEllGet(A, c_loc(rows), c_loc(cols), c_loc(nz), c_loc(ld), p1, p2, &
       c_loc(t1), c_loc(base), c_loc(vt)))
  call ell_ok("hipsparseBlockedEllGet")
  call hipsparseCheck(hipsparseDestroySpMat(A))
  call hipsparseCheck(hipsparseCreateConstBlockedEll(A, n, n, bs, ellc, dEll, dVal, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call clear()
  call hipsparseCheck(hipsparseConstBlockedEllGet(A, c_loc(rows), c_loc(cols), c_loc(nz), c_loc(ld), p1, p2, &
       c_loc(t1), c_loc(base), c_loc(vt)))
  call ell_ok("hipsparseConstBlockedEllGet")
  call hipsparseCheck(hipsparseDestroySpMat(A))

  ! Dense 2x2 matrix, column major, ld = 2
  call hipsparseCheck(hipsparseCreateDnMat(B, 2_c_int64_t, 2_c_int64_t, 2_c_int64_t, dDense, HIP_R_64F, &
       HIPSPARSE_ORDER_COL))
  rows = -1
  cols = -1
  ld = -1
  vt = -1
  order = -1
  p1 = c_null_ptr
  call hipsparseCheck(hipsparseDnMatGet(B, c_loc(rows), c_loc(cols), c_loc(ld), p1, c_loc(vt), c_loc(order)))
  if (rows /= 2 .or. cols /= 2 .or. ld /= 2 .or. vt /= HIP_R_64F .or. order /= HIPSPARSE_ORDER_COL) then
    write(*,*) "FAILED! hipsparseDnMatGet: ", rows, cols, ld, vt, order
    call exit(1)
  end if
  call same("hipsparseDnMatGet values", p1, dDense)
  call hipsparseCheck(hipsparseDnMatSetValues(B, dDense2))
  p1 = c_null_ptr
  call hipsparseCheck(hipsparseDnMatGetValues(B, p1))
  call same("hipsparseDnMatSetValues/GetValues", p1, dDense2)
  call hipsparseCheck(hipsparseDnMatSetStridedBatch(B, 2, 4_c_int64_t))
  cnt = -1
  stride = -1
  call hipsparseCheck(hipsparseDnMatGetStridedBatch(B, c_loc(cnt), c_loc(stride)))
  if (cnt /= 2 .or. stride /= 4) then
    write(*,*) "FAILED! hipsparseDnMatGetStridedBatch: ", cnt, stride, " expected 2 4"
    call exit(1)
  end if
  call hipsparseCheck(hipsparseDestroyDnMat(B))
  call hipsparseCheck(hipsparseCreateConstDnMat(B, 2_c_int64_t, 2_c_int64_t, 2_c_int64_t, dDense, HIP_R_64F, &
       HIPSPARSE_ORDER_COL))
  p1 = c_null_ptr
  call hipsparseCheck(hipsparseConstDnMatGetValues(B, p1))
  call same("hipsparseConstDnMatGetValues", p1, dDense)
  call hipsparseCheck(hipsparseDestroyDnMat(B))

  call hipCheck(hipFree(dPtr))
  call hipCheck(hipFree(dInd))
  call hipCheck(hipFree(dVal))
  call hipCheck(hipFree(dPtr2))
  call hipCheck(hipFree(dInd2))
  call hipCheck(hipFree(dVal2))
  call hipCheck(hipFree(dDense))
  call hipCheck(hipFree(dDense2))
  call hipCheck(hipFree(dEll))
  write(*,*) "PASSED!"

contains

  subroutine ieq(what, got, expect)
    character(len=*), intent(in) :: what
    integer(c_int), intent(in) :: got, expect
    if (got /= expect) then
      write(*,*) "FAILED! ", what, " = ", got, " expected ", expect
      call exit(1)
    end if
  end subroutine ieq

  ! A getter must return the buffer the descriptor was given.
  subroutine same(what, got, expect)
    character(len=*), intent(in) :: what
    type(c_ptr), intent(in) :: got, expect
    if (.not. c_associated(got, expect)) then
      write(*,*) "FAILED! ", what, " returned another pointer"
      call exit(1)
    end if
  end subroutine same

  ! Reset the getter outputs.
  subroutine clear()
    rows = -1
    cols = -1
    nz = -1
    ld = -1
    t1 = -1
    t2 = -1
    base = -1
    vt = -1
    p1 = c_null_ptr
    p2 = c_null_ptr
    p3 = c_null_ptr
  end subroutine clear

  ! The outputs of a CSR, COO or CSC getter.
  subroutine sparse_ok(what, m, k, e1, e2, e3, itype)
    character(len=*), intent(in) :: what
    integer(c_int64_t), intent(in) :: m, k
    type(c_ptr), intent(in) :: e1, e2, e3
    integer(c_int), intent(in) :: itype
    if (rows /= m .or. cols /= m .or. nz /= k .or. t1 /= itype .or. t2 /= itype .or. &
        base /= HIPSPARSE_INDEX_BASE_ZERO .or. vt /= HIP_R_64F) then
      write(*,*) "FAILED! ", what, ": ", rows, cols, nz, t1, t2, base, vt
      call exit(1)
    end if
    call same(what, p1, e1)
    call same(what, p2, e2)
    call same(what, p3, e3)
  end subroutine sparse_ok

  ! The outputs of a Blocked ELL getter: 4x4, block size 1, ellCols 2.
  subroutine ell_ok(what)
    character(len=*), intent(in) :: what
    if (rows /= n .or. cols /= n .or. nz /= bs .or. ld /= ellc .or. t1 /= HIPSPARSE_INDEX_32I .or. &
        base /= HIPSPARSE_INDEX_BASE_ZERO .or. vt /= HIP_R_64F) then
      write(*,*) "FAILED! ", what, ": ", rows, cols, nz, ld, t1, base, vt
      call exit(1)
    end if
    call same(what, p1, dEll)
    call same(what, p2, dVal)
  end subroutine ell_ok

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
end program hipsparse_descr_accessors_test
