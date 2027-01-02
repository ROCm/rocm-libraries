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
! hipsparse prune routines in single and double precision
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! A = [ 1 4  0 ]
!     [ 2 1 -3 ]   (dense column-major, and in CSR with its 7 nonzeros)
!     [ 0 5  2 ]
!   pruneDense2csr, pruneCsr2csr (bufferSize, bufferSizeExt, Nnz, prune) with
!     threshold 1.5 keep |a| > 1.5: [ . 4 . / 2 . -3 / . 5 2 ], 5 nonzeros
!   pruneDense2csrByPercentage with 60 percent: the sorted magnitudes of the 9
!     entries are 0 0 1 1 2 2 3 4 5, the threshold is the 5th or 6th (both
!     2), which keeps [ . 4 . / . . -3 / . 5 . ], 3 nonzeros
!   pruneCsr2csrByPercentage with 45 percent: the sorted magnitudes of the 7
!     nonzeros are 1 1 2 2 3 4 5, the threshold is the 3rd or 4th (both 2),
!     which gives the same 3 nonzeros
! (each with bufferSize, bufferSizeExt, NnzByPercentage and a prune info).
!!!!!!!!!!!!!!
!
program hipsparse_prune_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 3, nnzA = 7
  complex(c_double), parameter :: dense0(m*m) = (/1, 2, 0, 4, 1, 5, 0, -3, 2/)
  integer(c_int), parameter :: aptr(m+1) = (/0, 2, 5, 7/), aind(nnzA) = (/0, 1, 0, 1, 2, 1, 2/)
  complex(c_double), parameter :: aval(nnzA) = (/1, 4, 2, 1, -3, 5, 2/)
  ! threshold 1.5
  integer(c_int), parameter :: tptr(m+1) = (/0, 1, 3, 5/), tind(5) = (/1, 0, 2, 1, 2/)
  complex(c_double), parameter :: tval(5) = (/4, 2, -3, 5, 2/)
  ! by percentage
  integer(c_int), parameter :: pptr(m+1) = (/0, 1, 2, 3/), pind(3) = (/1, 2, 1/)
  complex(c_double), parameter :: pval(3) = (/4, -3, 5/)
  complex(c_double), parameter :: thr = (1.5d0, 0.0d0)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr, info = c_null_ptr
  type(c_ptr) :: dA, dAPtr, dAIdx, dAVal, dCPtr, dCIdx, dCVal, dBuf
  integer(c_size_t), target :: s1, s2
  integer(c_int), target :: total
  integer :: p

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_prune_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descr))
  call puti(aptr, dAPtr)
  call puti(aind, dAIdx)
  call hipCheck(hipMalloc(dCPtr, (m+1) * 4_c_size_t))
  call hipCheck(hipMalloc(dCIdx, m * m * 4_c_size_t))

  do p = 1, 2
    call put(p, dense0, dA)
    call put(p, aval, dAVal)
    call zeros(p, m*m, dCVal)

    ! pruneDense2csr
    s1 = -1
    s2 = -1
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneDense2csr_bufferSize(handle, m, m, dA, m, hs(p, thr, 1), descr, dCVal, &
           dCPtr, dCIdx, c_loc(s1)))
    case (2)
      call hipsparseCheck(hipsparseDpruneDense2csr_bufferSize(handle, m, m, dA, m, hs(p, thr, 1), descr, dCVal, &
           dCPtr, dCIdx, c_loc(s1)))
    end select
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneDense2csr_bufferSizeExt(handle, m, m, dA, m, hs(p, thr, 1), descr, dCVal, &
           dCPtr, dCIdx, c_loc(s2)))
    case (2)
      call hipsparseCheck(hipsparseDpruneDense2csr_bufferSizeExt(handle, m, m, dA, m, hs(p, thr, 1), descr, dCVal, &
           dCPtr, dCIdx, c_loc(s2)))
    end select
    call sizes_ok("pruneDense2csr_bufferSize(Ext)", p)
    call clear()
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneDense2csrNnz(handle, m, m, dA, m, hs(p, thr, 1), descr, dCPtr, &
           c_loc(total), dBuf))
    case (2)
      call hipsparseCheck(hipsparseDpruneDense2csrNnz(handle, m, m, dA, m, hs(p, thr, 1), descr, dCPtr, &
           c_loc(total), dBuf))
    end select
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneDense2csr(handle, m, m, dA, m, hs(p, thr, 1), descr, dCVal, dCPtr, dCIdx, &
           dBuf))
    case (2)
      call hipsparseCheck(hipsparseDpruneDense2csr(handle, m, m, dA, m, hs(p, thr, 1), descr, dCVal, dCPtr, dCIdx, &
           dBuf))
    end select
    call result_ok("pruneDense2csr", p, tptr, tind, tval)
    call hipCheck(hipFree(dBuf))

    ! pruneCsr2csr
    s1 = -1
    s2 = -1
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneCsr2csr_bufferSize(handle, m, m, nnzA, descr, dAVal, dAPtr, dAIdx, hs(p, &
           thr, 1), descr, dCVal, dCPtr, dCIdx, c_loc(s1)))
    case (2)
      call hipsparseCheck(hipsparseDpruneCsr2csr_bufferSize(handle, m, m, nnzA, descr, dAVal, dAPtr, dAIdx, hs(p, &
           thr, 1), descr, dCVal, dCPtr, dCIdx, c_loc(s1)))
    end select
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneCsr2csr_bufferSizeExt(handle, m, m, nnzA, descr, dAVal, dAPtr, dAIdx, &
           hs(p, thr, 1), descr, dCVal, dCPtr, dCIdx, c_loc(s2)))
    case (2)
      call hipsparseCheck(hipsparseDpruneCsr2csr_bufferSizeExt(handle, m, m, nnzA, descr, dAVal, dAPtr, dAIdx, &
           hs(p, thr, 1), descr, dCVal, dCPtr, dCIdx, c_loc(s2)))
    end select
    call sizes_ok("pruneCsr2csr_bufferSize(Ext)", p)
    call clear()
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneCsr2csrNnz(handle, m, m, nnzA, descr, dAVal, dAPtr, dAIdx, hs(p, thr, 1), &
           descr, dCPtr, c_loc(total), dBuf))
    case (2)
      call hipsparseCheck(hipsparseDpruneCsr2csrNnz(handle, m, m, nnzA, descr, dAVal, dAPtr, dAIdx, hs(p, thr, 1), &
           descr, dCPtr, c_loc(total), dBuf))
    end select
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneCsr2csr(handle, m, m, nnzA, descr, dAVal, dAPtr, dAIdx, hs(p, thr, 1), &
           descr, dCVal, dCPtr, dCIdx, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDpruneCsr2csr(handle, m, m, nnzA, descr, dAVal, dAPtr, dAIdx, hs(p, thr, 1), &
           descr, dCVal, dCPtr, dCIdx, dBuf))
    end select
    call result_ok("pruneCsr2csr", p, tptr, tind, tval)
    call hipCheck(hipFree(dBuf))

    ! pruneDense2csrByPercentage
    call hipsparseCheck(hipsparseCreatePruneInfo(info))
    s1 = -1
    s2 = -1
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneDense2csrByPercentage_bufferSize(handle, m, m, dA, m, 60.0_c_float, &
           descr, dCVal, dCPtr, dCIdx, info, c_loc(s1)))
    case (2)
      call hipsparseCheck(hipsparseDpruneDense2csrByPercentage_bufferSize(handle, m, m, dA, m, 60.0_c_double, &
           descr, dCVal, dCPtr, dCIdx, info, c_loc(s1)))
    end select
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneDense2csrByPercentage_bufferSizeExt(handle, m, m, dA, m, 60.0_c_float, &
           descr, dCVal, dCPtr, dCIdx, info, c_loc(s2)))
    case (2)
      call hipsparseCheck(hipsparseDpruneDense2csrByPercentage_bufferSizeExt(handle, m, m, dA, m, 60.0_c_double, &
           descr, dCVal, dCPtr, dCIdx, info, c_loc(s2)))
    end select
    call sizes_ok("pruneDense2csrByPercentage_bufferSize(Ext)", p)
    call clear()
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneDense2csrNnzByPercentage(handle, m, m, dA, m, 60.0_c_float, descr, dCPtr, &
           c_loc(total), info, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDpruneDense2csrNnzByPercentage(handle, m, m, dA, m, 60.0_c_double, descr, &
           dCPtr, c_loc(total), info, dBuf))
    end select
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneDense2csrByPercentage(handle, m, m, dA, m, 60.0_c_float, descr, dCVal, &
           dCPtr, dCIdx, info, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDpruneDense2csrByPercentage(handle, m, m, dA, m, 60.0_c_double, descr, dCVal, &
           dCPtr, dCIdx, info, dBuf))
    end select
    call result_ok("pruneDense2csrByPercentage", p, pptr, pind, pval)
    call hipCheck(hipFree(dBuf))
    call hipsparseCheck(hipsparseDestroyPruneInfo(info))

    ! pruneCsr2csrByPercentage
    call hipsparseCheck(hipsparseCreatePruneInfo(info))
    s1 = -1
    s2 = -1
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneCsr2csrByPercentage_bufferSize(handle, m, m, nnzA, descr, dAVal, dAPtr, &
           dAIdx, 45.0_c_float, descr, dCVal, dCPtr, dCIdx, info, c_loc(s1)))
    case (2)
      call hipsparseCheck(hipsparseDpruneCsr2csrByPercentage_bufferSize(handle, m, m, nnzA, descr, dAVal, dAPtr, &
           dAIdx, 45.0_c_double, descr, dCVal, dCPtr, dCIdx, info, c_loc(s1)))
    end select
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneCsr2csrByPercentage_bufferSizeExt(handle, m, m, nnzA, descr, dAVal, &
           dAPtr, dAIdx, 45.0_c_float, descr, dCVal, dCPtr, dCIdx, info, c_loc(s2)))
    case (2)
      call hipsparseCheck(hipsparseDpruneCsr2csrByPercentage_bufferSizeExt(handle, m, m, nnzA, descr, dAVal, &
           dAPtr, dAIdx, 45.0_c_double, descr, dCVal, dCPtr, dCIdx, info, c_loc(s2)))
    end select
    call sizes_ok("pruneCsr2csrByPercentage_bufferSize(Ext)", p)
    call clear()
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneCsr2csrNnzByPercentage(handle, m, m, nnzA, descr, dAVal, dAPtr, dAIdx, &
           45.0_c_float, descr, dCPtr, c_loc(total), info, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDpruneCsr2csrNnzByPercentage(handle, m, m, nnzA, descr, dAVal, dAPtr, dAIdx, &
           45.0_c_double, descr, dCPtr, c_loc(total), info, dBuf))
    end select
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSpruneCsr2csrByPercentage(handle, m, m, nnzA, descr, dAVal, dAPtr, dAIdx, &
           45.0_c_float, descr, dCVal, dCPtr, dCIdx, info, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDpruneCsr2csrByPercentage(handle, m, m, nnzA, descr, dAVal, dAPtr, dAIdx, &
           45.0_c_double, descr, dCVal, dCPtr, dCIdx, info, dBuf))
    end select
    call result_ok("pruneCsr2csrByPercentage", p, pptr, pind, pval)
    call hipCheck(hipFree(dBuf))
    call hipsparseCheck(hipsparseDestroyPruneInfo(info))

    call hipCheck(hipFree(dA))
    call hipCheck(hipFree(dAVal))
    call hipCheck(hipFree(dCVal))
  end do

  call hipCheck(hipFree(dAPtr))
  call hipCheck(hipFree(dAIdx))
  call hipCheck(hipFree(dCPtr))
  call hipCheck(hipFree(dCIdx))
  call hipsparseCheck(hipsparseDestroyMatDescr(descr))
  call hipsparseCheck(hipsparseDestroy(handle))
  write(*,*) "PASSED!"

contains

  ! Both size queries must have written a size (s1 and s2 start at -1), then
  ! allocate dBuf with the larger one.
  subroutine sizes_ok(what, p)
    character(len=*), intent(in) :: what
    integer, intent(in) :: p
    if (s1 < 0 .or. s2 < 0) then
      write(*,*) "FAILED! hipsparse", pname(p), what, " did not write the size: ", s1, s2
      call exit(1)
    end if
    call hipCheck(hipMalloc(dBuf, max(s1, s2, 1_c_size_t)))
  end subroutine sizes_ok

  ! Reset the output CSR arrays and the nonzero count.
  subroutine clear()
    total = -1
    call hipCheck(hipMemset(dCPtr, 0, (m+1) * 4_c_size_t))
    call hipCheck(hipMemset(dCIdx, 0, m * m * 4_c_size_t))
  end subroutine clear

  ! The pruned CSR matrix and its nonzero count.
  subroutine result_ok(what, p, eptr, eind, eval)
    character(len=*), intent(in) :: what
    integer, intent(in) :: p
    integer(c_int), intent(in) :: eptr(:), eind(:)
    complex(c_double), intent(in) :: eval(:)
    call checki("hipsparse"//pname(p)//what//" nnz", (/total/), (/size(eind)/))
    call checki("hipsparse"//pname(p)//what//" row pointer", geti(dCPtr, m+1), eptr)
    call checki("hipsparse"//pname(p)//what//" columns", geti(dCIdx, size(eind)), eind)
    call check(what//" values", p, get(p, dCVal, size(eind)), eval)
  end subroutine result_ok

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
end program hipsparse_prune_variants
