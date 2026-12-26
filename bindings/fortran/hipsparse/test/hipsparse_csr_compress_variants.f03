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
! hipsparse nnz counting and CSR compression in every precision
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
!   nnz: the nonzeros per row of the dense column-major 3x3 matrix
!          [ 1 . 2 ]
!          [ . 3 . ]   are (2, 1, 2), 5 in total
!          [ 4 . 5 ]
!   nnz_compress, csr2csr_compress: the CSR matrix
!          [ a1  0.25 a2 ]
!          [ .   a3   .  ]   a = (1+i, 2, 3-i, 5+2i) (real part for s and d)
!          [ 0.25 .   a4 ]
!        with tol = 0.5 keeps (2, 1, 1) entries per row, 4 in total, and the
!        compressed CSR holds a1 a2 / a3 / a4.
!!!!!!!!!!!!!!
!
program hipsparse_csr_compress_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 3, nnzA = 6, nnzC = 4
  complex(c_double), parameter :: dense0(m*m) = (/1, 0, 4, 0, 3, 0, 2, 0, 5/)
  complex(c_double), parameter :: a(nnzA) = (/(1.0d0, 1.0d0), (0.25d0, 0.0d0), (2.0d0, 0.0d0), &
       (3.0d0, -1.0d0), (0.25d0, 0.0d0), (5.0d0, 2.0d0)/)
  integer(c_int), parameter :: rowptrA(m+1) = (/0, 3, 4, 6/), colindA(nnzA) = (/0, 1, 2, 1, 0, 2/)
  integer(c_int), parameter :: rowptrC(m+1) = (/0, 2, 3, 4/), colindC(nnzC) = (/0, 2, 1, 2/)
  integer, parameter :: keep(nnzC) = (/1, 3, 4, 6/)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr
  type(c_ptr) :: dDense, dCount, dPtrA, dIdxA, dValA, dPtrC, dIdxC, dValC
  complex(c_double) :: av(nnzA)
  integer(c_int), target :: total
  integer :: p

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_csr_compress_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descr))
  call puti(rowptrA, dPtrA)
  call puti(colindA, dIdxA)
  call hipCheck(hipMalloc(dCount, m * 4_c_size_t))
  call hipCheck(hipMalloc(dPtrC, (m+1) * 4_c_size_t))
  call hipCheck(hipMalloc(dIdxC, nnzC * 4_c_size_t))

  do p = 1, 4
    ! nnz of the dense matrix
    call put(p, dense0, dDense)
    call hipCheck(hipMemset(dCount, 0, m * 4_c_size_t))
    total = -1
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSnnz(handle, HIPSPARSE_DIRECTION_ROW, m, m, descr, dDense, m, dCount, c_loc(total)))
    case (2)
      call hipsparseCheck(hipsparseDnnz(handle, HIPSPARSE_DIRECTION_ROW, m, m, descr, dDense, m, dCount, c_loc(total)))
    case (3)
      call hipsparseCheck(hipsparseCnnz(handle, HIPSPARSE_DIRECTION_ROW, m, m, descr, dDense, m, dCount, c_loc(total)))
    case (4)
      call hipsparseCheck(hipsparseZnnz(handle, HIPSPARSE_DIRECTION_ROW, m, m, descr, dDense, m, dCount, c_loc(total)))
    end select
    call checki("hipsparse"//pname(p)//"nnz per row", geti(dCount, m), (/2, 1, 2/))
    call checki("hipsparse"//pname(p)//"nnz total", (/total/), (/5/))

    ! nnz_compress
    av = cast(p, a)
    call put(p, av, dValA)
    call zeros(p, nnzC, dValC)
    call hipCheck(hipMemset(dCount, 0, m * 4_c_size_t))
    total = -1
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSnnz_compress(handle, m, descr, dValA, dPtrA, dCount, c_loc(total), 0.5_c_float))
    case (2)
      call hipsparseCheck(hipsparseDnnz_compress(handle, m, descr, dValA, dPtrA, dCount, c_loc(total), 0.5_c_double))
    case (3)
      call hipsparseCheck(hipsparseCnnz_compress(handle, m, descr, dValA, dPtrA, dCount, c_loc(total), &
           (0.5_c_float, 0.0_c_float)))
    case (4)
      call hipsparseCheck(hipsparseZnnz_compress(handle, m, descr, dValA, dPtrA, dCount, c_loc(total), &
           (0.5_c_double, 0.0_c_double)))
    end select
    call hipCheck(hipDeviceSynchronize())
    call checki("hipsparse"//pname(p)//"nnz_compress per row", geti(dCount, m), (/2, 1, 1/))
    call checki("hipsparse"//pname(p)//"nnz_compress total", (/total/), (/nnzC/))

    ! csr2csr_compress, with the counts above
    call hipCheck(hipMemset(dPtrC, 0, (m+1) * 4_c_size_t))
    call hipCheck(hipMemset(dIdxC, 0, nnzC * 4_c_size_t))
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsr2csr_compress(handle, m, m, descr, dValA, dIdxA, dPtrA, nnzA, dCount, &
           dValC, dIdxC, dPtrC, 0.5_c_float))
    case (2)
      call hipsparseCheck(hipsparseDcsr2csr_compress(handle, m, m, descr, dValA, dIdxA, dPtrA, nnzA, dCount, &
           dValC, dIdxC, dPtrC, 0.5_c_double))
    case (3)
      call hipsparseCheck(hipsparseCcsr2csr_compress(handle, m, m, descr, dValA, dIdxA, dPtrA, nnzA, dCount, &
           dValC, dIdxC, dPtrC, (0.5_c_float, 0.0_c_float)))
    case (4)
      call hipsparseCheck(hipsparseZcsr2csr_compress(handle, m, m, descr, dValA, dIdxA, dPtrA, nnzA, dCount, &
           dValC, dIdxC, dPtrC, (0.5_c_double, 0.0_c_double)))
    end select
    call check("csr2csr_compress values", p, get(p, dValC, nnzC), av(keep))
    call checki("hipsparse"//pname(p)//"csr2csr_compress row pointer", geti(dPtrC, m+1), rowptrC)
    call checki("hipsparse"//pname(p)//"csr2csr_compress column indices", geti(dIdxC, nnzC), colindC)

    call hipCheck(hipFree(dDense))
    call hipCheck(hipFree(dValA))
    call hipCheck(hipFree(dValC))
  end do

  call hipCheck(hipFree(dCount))
  call hipCheck(hipFree(dPtrA))
  call hipCheck(hipFree(dIdxA))
  call hipCheck(hipFree(dPtrC))
  call hipCheck(hipFree(dIdxC))
  call hipsparseCheck(hipsparseDestroyMatDescr(descr))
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
end program hipsparse_csr_compress_variants
