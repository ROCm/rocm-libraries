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
! hipsparse BSR conversions and products in every precision
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! The 4x4 matrix (a = (1+i, 2, 3, 4-i, 5, 6+2i, 7), real part for s and d)
!   A = [ a1 a2 .  .  ]
!       [ .  a3 .  .  ]   with 2x2 blocks: block row 0 holds block (0,0),
!       [ .  .  a4 .  ]   block row 1 the blocks (1,0) and (1,1)
!       [ a5 .  a6 a7 ]
!   Xcsr2bsrNnz, csr2bsr  CSR -> BSR (row-major blocks), against the exact BSR
!   bsr2csr               BSR -> CSR, every block entry kept (12 entries)
!   bsrmv                 y = 2 A x + y                 x = (1, 1+i, 2, -1)
!   bsrmm                 C = 2 A B + C                 B 4x2 dense
!   bsrxmv                y = 2 A x + y on block row 1 only (the mask), the
!                         rows of block row 0 keep their value
! y and C start at all ones. The products are checked against the dense A.
!!!!!!!!!!!!!!
!
program hipsparse_bsr_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 4, nnz = 7, bd = 2, mb = 2, nnzb = 3, nc = 2
  complex(c_double), parameter :: a(nnz) = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (3.0d0, 0.0d0), &
       (4.0d0, -1.0d0), (5.0d0, 0.0d0), (6.0d0, 2.0d0), (7.0d0, 0.0d0)/)
  integer(c_int), parameter :: rowptr(m+1) = (/0, 2, 3, 4, 7/), colind(nnz) = (/0, 1, 1, 2, 0, 2, 3/)
  integer(c_int), parameter :: browptr(mb+1) = (/0, 1, 3/), bcolind(nnzb) = (/0, 0, 1/)
  ! BSR values (row-major blocks) as indices into a, 0 for an explicit zero
  integer, parameter :: bmap(nnzb*bd*bd) = (/1, 2, 0, 3,  0, 0, 5, 0,  4, 0, 6, 7/)
  ! bsr2csr output
  integer(c_int), parameter :: frowptr(m+1) = (/0, 2, 4, 8, 12/)
  integer(c_int), parameter :: fcolind(12) = (/0, 1, 0, 1, 0, 1, 2, 3, 0, 1, 2, 3/)
  integer, parameter :: fmap(12) = (/1, 2, 0, 3, 0, 0, 4, 0, 5, 0, 6, 7/)
  ! bsrxmv: block row 1 only
  integer(c_int), parameter :: mask(1) = (/1/), bstart(mb) = (/0, 1/), bend(mb) = (/1, 3/)
  complex(c_double), parameter :: x0(m) = (/(1.0d0, 0.0d0), (1.0d0, 1.0d0), (2.0d0, 0.0d0), (-1.0d0, 0.0d0)/)
  complex(c_double), parameter :: b0(m*nc) = (/1, 2, 3, 4, 5, 6, 7, 8/)
  complex(c_double), parameter :: alpha = (2.0d0, 0.0d0), beta = (1.0d0, 0.0d0)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, descrA = c_null_ptr, descrC = c_null_ptr
  type(c_ptr) :: dPtr, dIdx, dVal, dBPtr, dBIdx, dBVal, dFPtr, dFIdx, dFVal
  type(c_ptr) :: dMask, dStart, dEnd, dX, dY, dB, dC
  complex(c_double) :: av(nnz), az(0:nnz), dense(m,m), x(m), bm(m,nc), ones(m*nc), ey(m)
  integer(c_int), target :: nb
  integer :: p, i

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_bsr_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descrA))
  call hipsparseCheck(hipsparseCreateMatDescr(descrC))
  call puti(rowptr, dPtr)
  call puti(colind, dIdx)
  call puti(mask, dMask)
  call puti(bstart, dStart)
  call puti(bend, dEnd)
  call hipCheck(hipMalloc(dBPtr, (mb+1) * 4_c_size_t))
  call hipCheck(hipMalloc(dBIdx, nnzb * 4_c_size_t))
  call hipCheck(hipMalloc(dFPtr, (m+1) * 4_c_size_t))
  call hipCheck(hipMalloc(dFIdx, 12 * 4_c_size_t))
  ones = (1.0d0, 0.0d0)

  ! Block structure, shared by every precision
  nb = -1
  call hipsparseCheck(hipsparseXcsr2bsrNnz(handle, HIPSPARSE_DIRECTION_ROW, m, m, descrA, dPtr, dIdx, bd, &
       descrC, dBPtr, c_loc(nb)))
  call hipCheck(hipDeviceSynchronize())
  if (nb /= nnzb) then
    write(*,*) "FAILED! hipsparseXcsr2bsrNnz nnzb = ", nb, " expected ", nnzb
    call exit(1)
  end if
  call checki("hipsparseXcsr2bsrNnz row pointer", geti(dBPtr, mb+1), browptr)

  do p = 1, 4
    av = cast(p, a)
    az(0) = (0.0d0, 0.0d0)
    az(1:nnz) = av
    dense = (0.0d0, 0.0d0)
    do i = 1, m
      dense(i, colind(rowptr(i)+1:rowptr(i+1))+1) = av(rowptr(i)+1:rowptr(i+1))
    end do
    x = cast(p, x0)
    bm = reshape(cast(p, b0), (/m, nc/))
    call put(p, av, dVal)
    call zeros(p, nnzb*bd*bd, dBVal)
    call zeros(p, 12, dFVal)
    call hipCheck(hipMemset(dBIdx, 0, nnzb * 4_c_size_t))
    call hipCheck(hipMemset(dFPtr, 0, (m+1) * 4_c_size_t))
    call hipCheck(hipMemset(dFIdx, 0, 12 * 4_c_size_t))
    call put(p, x, dX)
    call put(p, ones(1:m), dY)
    call put(p, cast(p, b0), dB)
    call put(p, ones, dC)

    ! csr2bsr, then bsr2csr
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsr2bsr(handle, HIPSPARSE_DIRECTION_ROW, m, m, descrA, dVal, dPtr, dIdx, bd, &
           descrC, dBVal, dBPtr, dBIdx))
      call hipsparseCheck(hipsparseSbsr2csr(handle, HIPSPARSE_DIRECTION_ROW, mb, mb, descrC, dBVal, dBPtr, dBIdx, &
           bd, descrA, dFVal, dFPtr, dFIdx))
    case (2)
      call hipsparseCheck(hipsparseDcsr2bsr(handle, HIPSPARSE_DIRECTION_ROW, m, m, descrA, dVal, dPtr, dIdx, bd, &
           descrC, dBVal, dBPtr, dBIdx))
      call hipsparseCheck(hipsparseDbsr2csr(handle, HIPSPARSE_DIRECTION_ROW, mb, mb, descrC, dBVal, dBPtr, dBIdx, &
           bd, descrA, dFVal, dFPtr, dFIdx))
    case (3)
      call hipsparseCheck(hipsparseCcsr2bsr(handle, HIPSPARSE_DIRECTION_ROW, m, m, descrA, dVal, dPtr, dIdx, bd, &
           descrC, dBVal, dBPtr, dBIdx))
      call hipsparseCheck(hipsparseCbsr2csr(handle, HIPSPARSE_DIRECTION_ROW, mb, mb, descrC, dBVal, dBPtr, dBIdx, &
           bd, descrA, dFVal, dFPtr, dFIdx))
    case (4)
      call hipsparseCheck(hipsparseZcsr2bsr(handle, HIPSPARSE_DIRECTION_ROW, m, m, descrA, dVal, dPtr, dIdx, bd, &
           descrC, dBVal, dBPtr, dBIdx))
      call hipsparseCheck(hipsparseZbsr2csr(handle, HIPSPARSE_DIRECTION_ROW, mb, mb, descrC, dBVal, dBPtr, dBIdx, &
           bd, descrA, dFVal, dFPtr, dFIdx))
    end select
    call check("csr2bsr values", p, get(p, dBVal, nnzb*bd*bd), az(bmap))
    call checki("csr2bsr block columns", geti(dBIdx, nnzb), bcolind)
    call check("bsr2csr values", p, get(p, dFVal, 12), az(fmap))
    call checki("bsr2csr row pointer", geti(dFPtr, m+1), frowptr)
    call checki("bsr2csr column indices", geti(dFIdx, 12), fcolind)

    ! bsrmv, bsrmm, bsrxmv on the BSR matrix
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSbsrmv(handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, mb, &
           nnzb, hs(p, alpha, 1), descrC, dBVal, dBPtr, dBIdx, bd, dX, hs(p, beta, 2), dY))
      call hipsparseCheck(hipsparseSbsrmm(handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nc, mb, nnzb, hs(p, alpha, 1), descrC, dBVal, dBPtr, dBIdx, bd, &
           dB, m, hs(p, beta, 2), dC, m))
    case (2)
      call hipsparseCheck(hipsparseDbsrmv(handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, mb, &
           nnzb, hs(p, alpha, 1), descrC, dBVal, dBPtr, dBIdx, bd, dX, hs(p, beta, 2), dY))
      call hipsparseCheck(hipsparseDbsrmm(handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nc, mb, nnzb, hs(p, alpha, 1), descrC, dBVal, dBPtr, dBIdx, bd, &
           dB, m, hs(p, beta, 2), dC, m))
    case (3)
      call hipsparseCheck(hipsparseCbsrmv(handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, mb, &
           nnzb, hs(p, alpha, 1), descrC, dBVal, dBPtr, dBIdx, bd, dX, hs(p, beta, 2), dY))
      call hipsparseCheck(hipsparseCbsrmm(handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nc, mb, nnzb, hs(p, alpha, 1), descrC, dBVal, dBPtr, dBIdx, bd, &
           dB, m, hs(p, beta, 2), dC, m))
    case (4)
      call hipsparseCheck(hipsparseZbsrmv(handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, mb, &
           nnzb, hs(p, alpha, 1), descrC, dBVal, dBPtr, dBIdx, bd, dX, hs(p, beta, 2), dY))
      call hipsparseCheck(hipsparseZbsrmm(handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, mb, nc, mb, nnzb, hs(p, alpha, 1), descrC, dBVal, dBPtr, dBIdx, bd, &
           dB, m, hs(p, beta, 2), dC, m))
    end select
    call check("bsrmv y", p, get(p, dY, m), alpha * matmul(dense, x) + beta * ones(1:m))
    call check("bsrmm C", p, get(p, dC, m*nc), reshape(alpha * matmul(dense, bm) + beta, (/m*nc/)))

    call upd(p, ones(1:m), dY)
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSbsrxmv(handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, 1, &
           mb, mb, nnzb, hs(p, alpha, 1), descrC, dBVal, dMask, dStart, dEnd, dBIdx, bd, dX, hs(p, beta, 2), dY))
    case (2)
      call hipsparseCheck(hipsparseDbsrxmv(handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, 1, &
           mb, mb, nnzb, hs(p, alpha, 1), descrC, dBVal, dMask, dStart, dEnd, dBIdx, bd, dX, hs(p, beta, 2), dY))
    case (3)
      call hipsparseCheck(hipsparseCbsrxmv(handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, 1, &
           mb, mb, nnzb, hs(p, alpha, 1), descrC, dBVal, dMask, dStart, dEnd, dBIdx, bd, dX, hs(p, beta, 2), dY))
    case (4)
      call hipsparseCheck(hipsparseZbsrxmv(handle, HIPSPARSE_DIRECTION_ROW, HIPSPARSE_OPERATION_NON_TRANSPOSE, 1, &
           mb, mb, nnzb, hs(p, alpha, 1), descrC, dBVal, dMask, dStart, dEnd, dBIdx, bd, dX, hs(p, beta, 2), dY))
    end select
    ey = alpha * matmul(dense, x) + beta * ones(1:m)
    ey(1:2) = ones(1:2)
    call check("bsrxmv y", p, get(p, dY, m), ey)

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dBVal))
    call hipCheck(hipFree(dFVal))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dC))
  end do

  call hipCheck(hipFree(dPtr))
  call hipCheck(hipFree(dIdx))
  call hipCheck(hipFree(dBPtr))
  call hipCheck(hipFree(dBIdx))
  call hipCheck(hipFree(dFPtr))
  call hipCheck(hipFree(dFIdx))
  call hipCheck(hipFree(dMask))
  call hipCheck(hipFree(dStart))
  call hipCheck(hipFree(dEnd))
  call hipsparseCheck(hipsparseDestroyMatDescr(descrA))
  call hipsparseCheck(hipsparseDestroyMatDescr(descrC))
  call hipsparseCheck(hipsparseDestroy(handle))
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
end program hipsparse_bsr_variants
