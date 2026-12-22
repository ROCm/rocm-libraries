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
! hipsparse CSR to general BSR and general BSR to BSC conversions in every
! precision (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! The 4x6 matrix (a = (1+i, 2, 3, 4-i, 5, 6+2i), real part for s and d)
!   A = [ a1 .  .  .  a2 .  ]
!       [ .  a3 .  .  .  .  ]
!       [ .  .  .  a4 .  .  ]
!       [ a5 .  .  .  .  a6 ]
!   csr2gebsr_bufferSize, Xcsr2gebsrNnz, csr2gebsr: CSR to 2x3 row-major
!     blocks, all four blocks nonzero
!   gebsr2gebsc_bufferSize, gebsr2gebsc: the same blocks ordered by block
!     column, (0,0), (1,0), (0,1), (1,1)
! The block values are compared with the entries of A.
!!!!!!!!!!!!!!
!
program hipsparse_gebsr_rocm_only_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 4, n = 6, nnz = 6, rbd = 2, cbd = 3, mb = 2, nb = 2, nnzb = 4
  integer(c_int), parameter :: bs = rbd * cbd
  complex(c_double), parameter :: a(nnz) = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (3.0d0, 0.0d0), &
       (4.0d0, -1.0d0), (5.0d0, 0.0d0), (6.0d0, 2.0d0)/)
  integer(c_int), parameter :: rowptr(m+1) = (/0, 2, 3, 4, 6/), colind(nnz) = (/0, 4, 1, 3, 0, 5/)
  integer(c_int), parameter :: bptr(mb+1) = (/0, 2, 4/), bcol(nnzb) = (/0, 1, 0, 1/)
  integer(c_int), parameter :: sptr(nb+1) = (/0, 2, 4/), srow(nnzb) = (/0, 1, 0, 1/)
  ! GEBSR block k (1-based) that is GEBSC block i
  integer, parameter :: border(nnzb) = (/1, 3, 2, 4/)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, descrA = c_null_ptr, descrC = c_null_ptr
  type(c_ptr) :: dPtr, dCol, dVal, dBPtr, dBCol, dBVal, dSPtr, dSRow, dSVal, dBuf
  complex(c_double) :: d(m,n), bv(nnzb*bs), sv(nnzb*bs)
  integer(c_size_t), target :: bufSize
  integer(c_int), target :: total
  integer :: p, i

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_gebsr_rocm_only_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descrA))
  call hipsparseCheck(hipsparseCreateMatDescr(descrC))
  call puti(rowptr, dPtr)
  call puti(colind, dCol)
  call hipCheck(hipMalloc(dBPtr, (mb+1) * 4_c_size_t))
  call hipCheck(hipMalloc(dBCol, nnzb * 4_c_size_t))
  call hipCheck(hipMalloc(dSPtr, (nb+1) * 4_c_size_t))
  call hipCheck(hipMalloc(dSRow, nnzb * 4_c_size_t))

  do p = 1, 4
    d = adense(cast(p, a))
    bv = blocks(d, rbd, cbd, bptr, bcol)
    do i = 1, nnzb
      sv((i-1)*bs+1:i*bs) = bv((border(i)-1)*bs+1:border(i)*bs)
    end do
    call put(p, cast(p, a), dVal)

    ! csr2gebsr
    bufSize = 0
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsr2gebsr_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, m, n, descrA, dVal, dPtr, &
           dCol, rbd, cbd, c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDcsr2gebsr_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, m, n, descrA, dVal, dPtr, &
           dCol, rbd, cbd, c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCcsr2gebsr_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, m, n, descrA, dVal, dPtr, &
           dCol, rbd, cbd, c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZcsr2gebsr_bufferSize(handle, HIPSPARSE_DIRECTION_ROW, m, n, descrA, dVal, dPtr, &
           dCol, rbd, cbd, c_loc(bufSize)))
    end select
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call hipCheck(hipMemset(dBPtr, 0, (mb+1) * 4_c_size_t))
    call hipCheck(hipMemset(dBCol, 0, nnzb * 4_c_size_t))
    total = -1
    call hipsparseCheck(hipsparseXcsr2gebsrNnz(handle, HIPSPARSE_DIRECTION_ROW, m, n, descrA, dPtr, dCol, descrC, &
         dBPtr, rbd, cbd, c_loc(total), dBuf))
    call hipCheck(hipDeviceSynchronize())
    call checki("hipsparseXcsr2gebsrNnz total", (/total/), (/nnzb/))
    call checki("hipsparseXcsr2gebsrNnz row pointer", geti(dBPtr, mb+1), bptr)
    call zeros(p, nnzb*bs, dBVal)
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsr2gebsr(handle, HIPSPARSE_DIRECTION_ROW, m, n, descrA, dVal, dPtr, dCol, &
           descrC, dBVal, dBPtr, dBCol, rbd, cbd, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDcsr2gebsr(handle, HIPSPARSE_DIRECTION_ROW, m, n, descrA, dVal, dPtr, dCol, &
           descrC, dBVal, dBPtr, dBCol, rbd, cbd, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCcsr2gebsr(handle, HIPSPARSE_DIRECTION_ROW, m, n, descrA, dVal, dPtr, dCol, &
           descrC, dBVal, dBPtr, dBCol, rbd, cbd, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZcsr2gebsr(handle, HIPSPARSE_DIRECTION_ROW, m, n, descrA, dVal, dPtr, dCol, &
           descrC, dBVal, dBPtr, dBCol, rbd, cbd, dBuf))
    end select
    call checki("hipsparse"//pname(p)//"csr2gebsr block columns", geti(dBCol, nnzb), bcol)
    call check("csr2gebsr values", p, get(p, dBVal, nnzb*bs), bv)
    call hipCheck(hipFree(dBuf))

    ! gebsr2gebsc
    bufSize = 0
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSgebsr2gebsc_bufferSize(handle, mb, nb, nnzb, dBVal, dBPtr, dBCol, rbd, cbd, &
           c_loc(bufSize)))
    case (2)
      call hipsparseCheck(hipsparseDgebsr2gebsc_bufferSize(handle, mb, nb, nnzb, dBVal, dBPtr, dBCol, rbd, cbd, &
           c_loc(bufSize)))
    case (3)
      call hipsparseCheck(hipsparseCgebsr2gebsc_bufferSize(handle, mb, nb, nnzb, dBVal, dBPtr, dBCol, rbd, cbd, &
           c_loc(bufSize)))
    case (4)
      call hipsparseCheck(hipsparseZgebsr2gebsc_bufferSize(handle, mb, nb, nnzb, dBVal, dBPtr, dBCol, rbd, cbd, &
           c_loc(bufSize)))
    end select
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call zeros(p, nnzb*bs, dSVal)
    call hipCheck(hipMemset(dSPtr, 0, (nb+1) * 4_c_size_t))
    call hipCheck(hipMemset(dSRow, 0, nnzb * 4_c_size_t))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSgebsr2gebsc(handle, mb, nb, nnzb, dBVal, dBPtr, dBCol, rbd, cbd, dSVal, dSRow, &
           dSPtr, HIPSPARSE_ACTION_NUMERIC, HIPSPARSE_INDEX_BASE_ZERO, dBuf))
    case (2)
      call hipsparseCheck(hipsparseDgebsr2gebsc(handle, mb, nb, nnzb, dBVal, dBPtr, dBCol, rbd, cbd, dSVal, dSRow, &
           dSPtr, HIPSPARSE_ACTION_NUMERIC, HIPSPARSE_INDEX_BASE_ZERO, dBuf))
    case (3)
      call hipsparseCheck(hipsparseCgebsr2gebsc(handle, mb, nb, nnzb, dBVal, dBPtr, dBCol, rbd, cbd, dSVal, dSRow, &
           dSPtr, HIPSPARSE_ACTION_NUMERIC, HIPSPARSE_INDEX_BASE_ZERO, dBuf))
    case (4)
      call hipsparseCheck(hipsparseZgebsr2gebsc(handle, mb, nb, nnzb, dBVal, dBPtr, dBCol, rbd, cbd, dSVal, dSRow, &
           dSPtr, HIPSPARSE_ACTION_NUMERIC, HIPSPARSE_INDEX_BASE_ZERO, dBuf))
    end select
    call checki("hipsparse"//pname(p)//"gebsr2gebsc column pointer", geti(dSPtr, nb+1), sptr)
    call checki("hipsparse"//pname(p)//"gebsr2gebsc block rows", geti(dSRow, nnzb), srow)
    call check("gebsr2gebsc values", p, get(p, dSVal, nnzb*bs), sv)

    call hipCheck(hipFree(dBuf))
    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBVal))
    call hipCheck(hipFree(dSVal))
  end do

  call hipCheck(hipFree(dPtr))
  call hipCheck(hipFree(dCol))
  call hipCheck(hipFree(dBPtr))
  call hipCheck(hipFree(dBCol))
  call hipCheck(hipFree(dSPtr))
  call hipCheck(hipFree(dSRow))
  call hipsparseCheck(hipsparseDestroyMatDescr(descrA))
  call hipsparseCheck(hipsparseDestroyMatDescr(descrC))
  call hipsparseCheck(hipsparseDestroy(handle))
  write(*,*) "PASSED!"

contains

  ! The dense 4x6 matrix A.
  function adense(av) result(d)
    complex(c_double), intent(in) :: av(nnz)
    complex(c_double) :: d(m,n)
    integer :: i, j
    d = (0.0d0, 0.0d0)
    do i = 1, m
      do j = rowptr(i) + 1, rowptr(i+1)
        d(i, colind(j)+1) = av(j)
      end do
    end do
  end function adense

  ! The values of the blocks (rbd x cbd, row-major) of d on a block pattern.
  function blocks(d, rbd, cbd, bptr, bcol) result(v)
    complex(c_double), intent(in) :: d(m,n)
    integer(c_int), intent(in) :: rbd, cbd, bptr(:), bcol(:)
    complex(c_double) :: v(size(bcol)*rbd*cbd)
    integer :: bi, k, r, c, pos
    pos = 0
    do bi = 1, size(bptr) - 1
      do k = bptr(bi) + 1, bptr(bi+1)
        do r = 1, rbd
          do c = 1, cbd
            pos = pos + 1
            v(pos) = d((bi-1)*rbd + r, bcol(k)*cbd + c)
          end do
        end do
      end do
    end do
  end function blocks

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
end program hipsparse_gebsr_rocm_only_variants
