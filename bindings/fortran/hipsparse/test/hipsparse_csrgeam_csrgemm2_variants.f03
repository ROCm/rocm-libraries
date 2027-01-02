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
! hipsparse csrgeam and csrgemm2 in every precision (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! With the 3x3 matrices
!   A = [ a1 .  a2 ]      B = [ .  1  . ]
!       [ .  a3 .  ]          [ 2  .  . ]   a = (1+i, 2, 3-i, 4, 5+2i)
!       [ a4 .  a5 ]          [ .  .  1 ]   (real part for s and d)
! and D the 3x3 identity:
!   XcsrgeamNnz, csrgeam                     C = 2 A + 3 B (7 nonzeros)
!   csrgemm2_bufferSizeExt, Xcsrgemm2Nnz,
!   csrgemm2                                 C = 2 A B + D (7 nonzeros)
! Each C is compared with the product of the dense matrices on the host.
!!!!!!!!!!!!!!
!
program hipsparse_csrgeam_csrgemm2_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 3, nnzA = 5, nnzB = 3, nnzC = 7, nnzD = 3
  complex(c_double), parameter :: a(nnzA) = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (3.0d0, -1.0d0), &
                                             (4.0d0, 0.0d0), (5.0d0, 2.0d0)/)
  integer(c_int), parameter :: aptr(m+1) = (/0, 2, 3, 5/), aind(nnzA) = (/0, 2, 1, 0, 2/)
  complex(c_double), parameter :: b(nnzB) = (/1, 2, 1/)
  integer(c_int), parameter :: bptr(m+1) = (/0, 1, 2, 3/), bind_(nnzB) = (/1, 0, 2/)
  complex(c_double), parameter :: dv(nnzD) = (/1, 1, 1/)
  integer(c_int), parameter :: dptr(m+1) = (/0, 1, 2, 3/), dind(nnzD) = (/0, 1, 2/)
  ! C patterns: geam is the union of A and B, gemm2 the pattern of A B plus D
  integer(c_int), parameter :: gptr(m+1) = (/0, 3, 5, 7/), gind(nnzC) = (/0, 1, 2, 0, 1, 0, 2/)
  integer(c_int), parameter :: mptr(m+1) = (/0, 3, 5, 7/), mind(nnzC) = (/0, 1, 2, 0, 1, 1, 2/)
  complex(c_double), parameter :: alpha = (2.0d0, 0.0d0), beta = (3.0d0, 0.0d0), one = (1.0d0, 0.0d0)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr, info = c_null_ptr
  type(c_ptr) :: dAPtr, dAIdx, dAVal, dBPtr, dBIdx, dBVal, dDPtr, dDIdx, dDVal, dCPtr, dCIdx, dCVal, dBuf
  complex(c_double) :: av(nnzA), dense(m,m)
  integer(c_size_t), target :: bufSize
  integer(c_int), target :: total
  integer :: p

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_csrgeam_csrgemm2_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descr))
  call puti(aptr, dAPtr)
  call puti(aind, dAIdx)
  call puti(bptr, dBPtr)
  call puti(bind_, dBIdx)
  call puti(dptr, dDPtr)
  call puti(dind, dDIdx)
  call hipCheck(hipMalloc(dCPtr, (m+1) * 4_c_size_t))
  call hipCheck(hipMalloc(dCIdx, m * m * 4_c_size_t))

  ! The pattern of C = alpha A + beta B does not depend on the precision
  total = -1
  call hipsparseCheck(hipsparseXcsrgeamNnz(handle, m, m, descr, nnzA, dAPtr, dAIdx, descr, nnzB, dBPtr, dBIdx, &
       descr, dCPtr, c_loc(total)))
  call hipCheck(hipDeviceSynchronize())
  call checki("hipsparseXcsrgeamNnz total", (/total/), (/nnzC/))
  call checki("hipsparseXcsrgeamNnz row pointer", geti(dCPtr, m+1), gptr)

  do p = 1, 4
    av = cast(p, a)
    call put(p, av, dAVal)
    call put(p, b, dBVal)
    call put(p, dv, dDVal)
    call zeros(p, m*m, dCVal)

    ! csrgeam
    call iupd(gptr, dCPtr)
    call hipCheck(hipMemset(dCIdx, 0, m * m * 4_c_size_t))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrgeam(handle, m, m, hs(p, alpha, 1), descr, nnzA, dAVal, dAPtr, dAIdx, &
           hs(p, beta, 2), descr, nnzB, dBVal, dBPtr, dBIdx, descr, dCVal, dCPtr, dCIdx))
    case (2)
      call hipsparseCheck(hipsparseDcsrgeam(handle, m, m, hs(p, alpha, 1), descr, nnzA, dAVal, dAPtr, dAIdx, &
           hs(p, beta, 2), descr, nnzB, dBVal, dBPtr, dBIdx, descr, dCVal, dCPtr, dCIdx))
    case (3)
      call hipsparseCheck(hipsparseCcsrgeam(handle, m, m, hs(p, alpha, 1), descr, nnzA, dAVal, dAPtr, dAIdx, &
           hs(p, beta, 2), descr, nnzB, dBVal, dBPtr, dBIdx, descr, dCVal, dCPtr, dCIdx))
    case (4)
      call hipsparseCheck(hipsparseZcsrgeam(handle, m, m, hs(p, alpha, 1), descr, nnzA, dAVal, dAPtr, dAIdx, &
           hs(p, beta, 2), descr, nnzB, dBVal, dBPtr, dBIdx, descr, dCVal, dCPtr, dCIdx))
    end select
    dense = alpha * densify(aptr, aind, av) + beta * densify(bptr, bind_, b)
    call checki("hipsparse"//pname(p)//"csrgeam columns", geti(dCIdx, nnzC), gind)
    call check("csrgeam C", p, get(p, dCVal, nnzC), pick(gptr, gind, dense))

    ! csrgemm2: C = alpha A B + D
    call hipsparseCheck(hipsparseCreateCsrgemm2Info(info))
    bufSize = 0
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrgemm2_bufferSizeExt(handle, m, m, m, hs(p, alpha, 1), descr, nnzA, dAPtr, &
           dAIdx, descr, nnzB, dBPtr, dBIdx, hs(p, one, 3), descr, nnzD, dDPtr, dDIdx, info, c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDcsrgemm2_bufferSizeExt(handle, m, m, m, hs(p, alpha, 1), descr, nnzA, dAPtr, &
           dAIdx, descr, nnzB, dBPtr, dBIdx, hs(p, one, 3), descr, nnzD, dDPtr, dDIdx, info, c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCcsrgemm2_bufferSizeExt(handle, m, m, m, hs(p, alpha, 1), descr, nnzA, dAPtr, &
           dAIdx, descr, nnzB, dBPtr, dBIdx, hs(p, one, 3), descr, nnzD, dDPtr, dDIdx, info, c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZcsrgemm2_bufferSizeExt(handle, m, m, m, hs(p, alpha, 1), descr, nnzA, dAPtr, &
           dAIdx, descr, nnzB, dBPtr, dBIdx, hs(p, one, 3), descr, nnzD, dDPtr, dDIdx, info, c_loc(bufSize)))
    end select
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call hipCheck(hipMemset(dCPtr, 0, (m+1) * 4_c_size_t))
    call hipCheck(hipMemset(dCIdx, 0, m * m * 4_c_size_t))
    total = -1
    call hipsparseCheck(hipsparseXcsrgemm2Nnz(handle, m, m, m, descr, nnzA, dAPtr, dAIdx, descr, nnzB, dBPtr, &
         dBIdx, descr, nnzD, dDPtr, dDIdx, descr, dCPtr, c_loc(total), info, dBuf))
    call hipCheck(hipDeviceSynchronize())
    call checki("hipsparseXcsrgemm2Nnz total", (/total/), (/nnzC/))
    call checki("hipsparseXcsrgemm2Nnz row pointer", geti(dCPtr, m+1), mptr)
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrgemm2(handle, m, m, m, hs(p, alpha, 1), descr, nnzA, dAVal, dAPtr, dAIdx, &
           descr, nnzB, dBVal, dBPtr, dBIdx, hs(p, one, 3), descr, nnzD, dDVal, dDPtr, dDIdx, &
           descr, dCVal, dCPtr, dCIdx, info, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDcsrgemm2(handle, m, m, m, hs(p, alpha, 1), descr, nnzA, dAVal, dAPtr, dAIdx, &
           descr, nnzB, dBVal, dBPtr, dBIdx, hs(p, one, 3), descr, nnzD, dDVal, dDPtr, dDIdx, &
           descr, dCVal, dCPtr, dCIdx, info, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCcsrgemm2(handle, m, m, m, hs(p, alpha, 1), descr, nnzA, dAVal, dAPtr, dAIdx, &
           descr, nnzB, dBVal, dBPtr, dBIdx, hs(p, one, 3), descr, nnzD, dDVal, dDPtr, dDIdx, &
           descr, dCVal, dCPtr, dCIdx, info, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZcsrgemm2(handle, m, m, m, hs(p, alpha, 1), descr, nnzA, dAVal, dAPtr, dAIdx, &
           descr, nnzB, dBVal, dBPtr, dBIdx, hs(p, one, 3), descr, nnzD, dDVal, dDPtr, dDIdx, &
           descr, dCVal, dCPtr, dCIdx, info, dBuf))
    end select
    dense = alpha * matmul(densify(aptr, aind, av), densify(bptr, bind_, b)) + densify(dptr, dind, dv)
    call checki("hipsparse"//pname(p)//"csrgemm2 columns", geti(dCIdx, nnzC), mind)
    call check("csrgemm2 C", p, get(p, dCVal, nnzC), pick(mptr, mind, dense))
    call hipsparseCheck(hipsparseDestroyCsrgemm2Info(info))
    call hipCheck(hipFree(dBuf))
    call hipCheck(hipFree(dAVal))
    call hipCheck(hipFree(dBVal))
    call hipCheck(hipFree(dDVal))
    call hipCheck(hipFree(dCVal))
  end do

  call hipCheck(hipFree(dAPtr))
  call hipCheck(hipFree(dAIdx))
  call hipCheck(hipFree(dBPtr))
  call hipCheck(hipFree(dBIdx))
  call hipCheck(hipFree(dDPtr))
  call hipCheck(hipFree(dDIdx))
  call hipCheck(hipFree(dCPtr))
  call hipCheck(hipFree(dCIdx))
  call hipsparseCheck(hipsparseDestroyMatDescr(descr))
  call hipsparseCheck(hipsparseDestroy(handle))
  write(*,*) "PASSED!"

contains

  ! The dense m x m matrix of a CSR matrix (0-based indices).
  function densify(ptr, ind, val) result(d)
    integer(c_int), intent(in) :: ptr(:), ind(:)
    complex(c_double), intent(in) :: val(:)
    complex(c_double) :: d(m,m)
    integer :: i, j
    d = (0.0d0, 0.0d0)
    do i = 1, m
      do j = ptr(i) + 1, ptr(i+1)
        d(i, ind(j)+1) = d(i, ind(j)+1) + val(j)
      end do
    end do
  end function densify

  ! The entries of the dense d at the positions of a CSR pattern, in CSR order.
  function pick(ptr, ind, d) result(v)
    integer(c_int), intent(in) :: ptr(:), ind(:)
    complex(c_double), intent(in) :: d(m,m)
    complex(c_double) :: v(size(ind))
    integer :: i, j
    do i = 1, m
      do j = ptr(i) + 1, ptr(i+1)
        v(j) = d(i, ind(j)+1)
      end do
    end do
  end function pick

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
end program hipsparse_csrgeam_csrgemm2_variants
