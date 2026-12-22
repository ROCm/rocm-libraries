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
! hipsparse legacy CSR level 2 and 3 routines and gemmi in every precision
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! With the sparse 3x3 matrix
!   S = [ a1  0  a2 ]
!       [ 0   a3 0  ]   a = (1+i, 2, 3-i, 4, 5+2i) (real part for s and d)
!       [ a4  0  a5 ]
! in CSR and CSC, alpha = 2 and beta = 1 (C starts at all ones):
!   csrmv   y = alpha S x + beta y           x = (1, 1+i, 2)
!   csrmm   C = alpha S B + beta C           B the 3x2 dense matrix below
!   csrmm2  the same through the csrmm2 entry point
!   gemmi   C = alpha D S + beta C           D the 2x3 dense matrix below
! Each result is compared with the product of the dense matrices on the host.
!!!!!!!!!!!!!!
!
program hipsparse_csrmv_csrmm_variants
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: m = 3, nnz = 5, nc = 2
  complex(c_double), parameter :: a(nnz) = (/(1.0d0, 1.0d0), (2.0d0, 0.0d0), (3.0d0, -1.0d0), &
                                            (4.0d0, 0.0d0), (5.0d0, 2.0d0)/)
  integer(c_int), parameter :: rowptr(m+1) = (/0, 2, 3, 5/), colind(nnz) = (/0, 2, 1, 0, 2/)
  integer(c_int), parameter :: colptr(m+1) = (/0, 2, 3, 5/), rowind(nnz) = (/0, 2, 1, 0, 2/)
  integer(c_int), parameter :: cscorder(nnz) = (/1, 4, 3, 2, 5/)
  complex(c_double), parameter :: x0(m) = (/(1.0d0, 0.0d0), (1.0d0, 1.0d0), (2.0d0, 0.0d0)/)
  complex(c_double), parameter :: b0(m*nc) = (/(1.0d0, 0.0d0), (3.0d0, 1.0d0), (5.0d0, 0.0d0), &
                                              (2.0d0, -1.0d0), (4.0d0, 0.0d0), (6.0d0, 0.0d0)/)
  complex(c_double), parameter :: d0(nc*m) = (/1, 4, 2, 5, 3, 6/)
  complex(c_double), parameter :: alpha = (2.0d0, 0.0d0), beta = (1.0d0, 0.0d0)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr
  type(c_ptr) :: dPtr, dIdx, dVal, dCPtr, dCIdx, dCVal, dX, dY, dB, dC
  complex(c_double) :: av(nnz), s(m,m), x(m), bm(m,nc), dm(nc,m), ones(m*m)
  integer :: p

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_csrmv_csrmm_variants' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call hipsparseCheck(hipsparseCreateMatDescr(descr))
  call puti(rowptr, dPtr)
  call puti(colind, dIdx)
  call puti(colptr, dCPtr)
  call puti(rowind, dCIdx)
  ones = (1.0d0, 0.0d0)

  do p = 1, 4
    av = cast(p, a)
    s = (0.0d0, 0.0d0)
    s(1,1) = av(1)
    s(1,3) = av(2)
    s(2,2) = av(3)
    s(3,1) = av(4)
    s(3,3) = av(5)
    x = cast(p, x0)
    bm = reshape(cast(p, b0), (/m, nc/))
    dm = reshape(cast(p, d0), (/nc, m/))
    call put(p, av, dVal)
    call put(p, av(cscorder), dCVal)
    call put(p, x, dX)
    call put(p, ones(1:m), dY)
    call put(p, cast(p, b0), dB)
    call put(p, ones(1:m*nc), dC)

    ! csrmv
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrmv(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, m, nnz, hs(p, alpha, 1), &
           descr, dVal, dPtr, dIdx, dX, hs(p, beta, 2), dY))
    case (2)
      call hipsparseCheck(hipsparseDcsrmv(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, m, nnz, hs(p, alpha, 1), &
           descr, dVal, dPtr, dIdx, dX, hs(p, beta, 2), dY))
    case (3)
      call hipsparseCheck(hipsparseCcsrmv(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, m, nnz, hs(p, alpha, 1), &
           descr, dVal, dPtr, dIdx, dX, hs(p, beta, 2), dY))
    case (4)
      call hipsparseCheck(hipsparseZcsrmv(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, m, nnz, hs(p, alpha, 1), &
           descr, dVal, dPtr, dIdx, dX, hs(p, beta, 2), dY))
    end select
    call check("csrmv y", p, get(p, dY, m), alpha * matmul(s, x) + beta * ones(1:m))

    ! csrmm
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrmm(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nc, m, nnz, &
           hs(p, alpha, 1), descr, dVal, dPtr, dIdx, dB, m, hs(p, beta, 2), dC, m))
    case (2)
      call hipsparseCheck(hipsparseDcsrmm(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nc, m, nnz, &
           hs(p, alpha, 1), descr, dVal, dPtr, dIdx, dB, m, hs(p, beta, 2), dC, m))
    case (3)
      call hipsparseCheck(hipsparseCcsrmm(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nc, m, nnz, &
           hs(p, alpha, 1), descr, dVal, dPtr, dIdx, dB, m, hs(p, beta, 2), dC, m))
    case (4)
      call hipsparseCheck(hipsparseZcsrmm(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nc, m, nnz, &
           hs(p, alpha, 1), descr, dVal, dPtr, dIdx, dB, m, hs(p, beta, 2), dC, m))
    end select
    call check("csrmm C", p, get(p, dC, m*nc), reshape(alpha * matmul(s, bm) + beta, (/m*nc/)))

    ! csrmm2
    call upd(p, ones(1:m*nc), dC)
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseScsrmm2(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nc, m, nnz, hs(p, alpha, 1), descr, dVal, dPtr, dIdx, &
           dB, m, hs(p, beta, 2), dC, m))
    case (2)
      call hipsparseCheck(hipsparseDcsrmm2(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nc, m, nnz, hs(p, alpha, 1), descr, dVal, dPtr, dIdx, &
           dB, m, hs(p, beta, 2), dC, m))
    case (3)
      call hipsparseCheck(hipsparseCcsrmm2(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nc, m, nnz, hs(p, alpha, 1), descr, dVal, dPtr, dIdx, &
           dB, m, hs(p, beta, 2), dC, m))
    case (4)
      call hipsparseCheck(hipsparseZcsrmm2(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, &
           HIPSPARSE_OPERATION_NON_TRANSPOSE, m, nc, m, nnz, hs(p, alpha, 1), descr, dVal, dPtr, dIdx, &
           dB, m, hs(p, beta, 2), dC, m))
    end select
    call check("csrmm2 C", p, get(p, dC, m*nc), reshape(alpha * matmul(s, bm) + beta, (/m*nc/)))

    ! gemmi: C (2x3) = alpha D S + beta C, with D in dB's place and S in CSC
    call hipCheck(hipFree(dB))
    call put(p, cast(p, d0), dB)
    call upd(p, ones(1:nc*m), dC)
    select case (p)
    case (1)
      call hipsparseCheck(hipsparseSgemmi(handle, nc, m, m, nnz, hs(p, alpha, 1), dB, nc, dCVal, dCPtr, dCIdx, &
           hs(p, beta, 2), dC, nc))
    case (2)
      call hipsparseCheck(hipsparseDgemmi(handle, nc, m, m, nnz, hs(p, alpha, 1), dB, nc, dCVal, dCPtr, dCIdx, &
           hs(p, beta, 2), dC, nc))
    case (3)
      call hipsparseCheck(hipsparseCgemmi(handle, nc, m, m, nnz, hs(p, alpha, 1), dB, nc, dCVal, dCPtr, dCIdx, &
           hs(p, beta, 2), dC, nc))
    case (4)
      call hipsparseCheck(hipsparseZgemmi(handle, nc, m, m, nnz, hs(p, alpha, 1), dB, nc, dCVal, dCPtr, dCIdx, &
           hs(p, beta, 2), dC, nc))
    end select
    call check("gemmi C", p, get(p, dC, nc*m), reshape(alpha * matmul(dm, s) + beta, (/nc*m/)))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dCVal))
    call hipCheck(hipFree(dX))
    call hipCheck(hipFree(dY))
    call hipCheck(hipFree(dB))
    call hipCheck(hipFree(dC))
  end do

  call hipCheck(hipFree(dPtr))
  call hipCheck(hipFree(dIdx))
  call hipCheck(hipFree(dCPtr))
  call hipCheck(hipFree(dCIdx))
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
end program hipsparse_csrmv_csrmm_variants
