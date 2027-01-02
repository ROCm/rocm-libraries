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
! hipsparse generic sparse vector routines and descriptor accessors
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! With the sparse vector x (n = 5, nnz = 3, indices 0, 2, 4, values 1, 2, 3)
! and the dense y = (1, 2, 3, 4, 5), in double precision:
!   SpVV (and its buffer size)   x . y = 1 + 6 + 15 = 22
!   Axpby  y = 2 x + 3 y         (3 y outside the indices of x)
!   Gather x = y(ind), Scatter y(ind) = x
!   Rot    x = 2 x + 3 y(ind), y(ind) = 2 y(ind) - 3 x
! The descriptor accessors are checked on the way: SpVecGetIndexBase,
! SpVecGetValues/SetValues, DnVecGetValues/SetValues and the Const getters
! of const descriptors built on the same buffers.
!!!!!!!!!!!!!!
!
program hipsparse_spvec_test
  use iso_c_binding
  use hip
  use hipsparse
  implicit none
  integer(c_int), parameter :: n = 5, nnz = 3
  integer(c_int), parameter :: ind(nnz) = (/0, 2, 4/)
  complex(c_double), parameter :: x0(nnz) = (/1, 2, 3/)
  complex(c_double), parameter :: x2(nnz) = (/10, 20, 30/)
  complex(c_double), parameter :: y0(n) = (/1, 2, 3, 4, 5/)
  ! Host scalars (alpha, beta, results) of each precision, see hs and rs.
  real(c_float), target :: hs_s(8)
  real(c_double), target :: hs_d(8)
  complex(c_float_complex), target :: hs_c(8)
  complex(c_double_complex), target :: hs_z(8)
  type(c_ptr) :: handle = c_null_ptr, vecX = c_null_ptr, vecY = c_null_ptr
  type(c_ptr) :: cvecX = c_null_ptr, cvecY = c_null_ptr
  type(c_ptr) :: dInd, dX, dX2, dY, dY2, dBuf, v
  integer(c_int), target :: base
  integer(c_size_t), target :: bufSize
  complex(c_double) :: ey(n), ex(nnz)

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_spvec_test' (Fortran 2003 interfaces) - "
  call hipsparseCheck(hipsparseCreate(handle))
  call puti(ind, dInd)
  call put(2, x0, dX)
  call put(2, x2, dX2)
  call put(2, y0, dY)
  call put(2, y0, dY2)
  call hipsparseCheck(hipsparseCreateSpVec(vecX, int(n,c_int64_t), int(nnz,c_int64_t), dInd, dX, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call hipsparseCheck(hipsparseCreateDnVec(vecY, int(n,c_int64_t), dY, HIP_R_64F))
  call hipsparseCheck(hipsparseCreateConstSpVec(cvecX, int(n,c_int64_t), int(nnz,c_int64_t), dInd, dX, &
       HIPSPARSE_INDEX_32I, HIPSPARSE_INDEX_BASE_ZERO, HIP_R_64F))
  call hipsparseCheck(hipsparseCreateConstDnVec(cvecY, int(n,c_int64_t), dY, HIP_R_64F))

  ! Accessors
  base = -1
  call hipsparseCheck(hipsparseSpVecGetIndexBase(vecX, c_loc(base)))
  if (base /= HIPSPARSE_INDEX_BASE_ZERO) then
    write(*,*) "FAILED! hipsparseSpVecGetIndexBase = ", base
    call exit(1)
  end if
  v = c_null_ptr
  call hipsparseCheck(hipsparseSpVecGetValues(vecX, v))
  call same("hipsparseSpVecGetValues", v, dX)
  v = c_null_ptr
  call hipsparseCheck(hipsparseDnVecGetValues(vecY, v))
  call same("hipsparseDnVecGetValues", v, dY)
  v = c_null_ptr
  call hipsparseCheck(hipsparseConstSpVecGetValues(cvecX, v))
  call same("hipsparseConstSpVecGetValues", v, dX)
  v = c_null_ptr
  call hipsparseCheck(hipsparseConstDnVecGetValues(cvecY, v))
  call same("hipsparseConstDnVecGetValues", v, dY)

  ! SpVV: x . y
  bufSize = 0
  call hipsparseCheck(hipsparseSpVV_bufferSize(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, vecX, vecY, &
       hs(2, (0.0d0, 0.0d0), 1), HIP_R_64F, c_loc(bufSize)))
  dBuf = c_null_ptr
  if (bufSize > 0) call hipCheck(hipMalloc(dBuf, bufSize))
  call hipsparseCheck(hipsparseSpVV(handle, HIPSPARSE_OPERATION_NON_TRANSPOSE, vecX, vecY, &
       hs(2, (0.0d0, 0.0d0), 1), HIP_R_64F, dBuf))
  call hipCheck(hipDeviceSynchronize())
  call check("SpVV", 2, (/rs(2, 1)/), (/sum(x0 * y0(ind+1))/))

  ! Axpby: y = 2 x + 3 y
  call hipsparseCheck(hipsparseAxpby(handle, hs(2, (2.0d0, 0.0d0), 2), vecX, hs(2, (3.0d0, 0.0d0), 3), vecY))
  ey = 3 * y0
  ey(ind+1) = ey(ind+1) + 2 * x0
  call check("Axpby y", 2, get(2, dY, n), ey)

  ! Gather from a fresh y set with DnVecSetValues
  call hipsparseCheck(hipsparseDnVecSetValues(vecY, dY2))
  v = c_null_ptr
  call hipsparseCheck(hipsparseDnVecGetValues(vecY, v))
  call same("hipsparseDnVecSetValues", v, dY2)
  call hipsparseCheck(hipsparseGather(handle, vecY, vecX))
  call check("Gather x", 2, get(2, dX, nnz), y0(ind+1))

  ! Scatter x2, set with SpVecSetValues
  call hipsparseCheck(hipsparseSpVecSetValues(vecX, dX2))
  v = c_null_ptr
  call hipsparseCheck(hipsparseSpVecGetValues(vecX, v))
  call same("hipsparseSpVecSetValues", v, dX2)
  call hipsparseCheck(hipsparseScatter(handle, vecX, vecY))
  ey = y0
  ey(ind+1) = x2
  call check("Scatter y", 2, get(2, dY2, n), ey)

  ! Rot with c = 2, s = 3 on x2 and the scattered y
  call hipsparseCheck(hipsparseRot(handle, hs(2, (2.0d0, 0.0d0), 4), hs(2, (3.0d0, 0.0d0), 5), vecX, vecY))
  ex = 2 * x2 + 3 * ey(ind+1)
  ey(ind+1) = 2 * ey(ind+1) - 3 * x2
  call check("Rot x", 2, get(2, dX2, nnz), ex)
  call check("Rot y", 2, get(2, dY2, n), ey)

  call hipsparseCheck(hipsparseDestroySpVec(cvecX))
  call hipsparseCheck(hipsparseDestroyDnVec(cvecY))
  call hipsparseCheck(hipsparseDestroySpVec(vecX))
  call hipsparseCheck(hipsparseDestroyDnVec(vecY))
  call hipsparseCheck(hipsparseDestroy(handle))
  if (c_associated(dBuf)) call hipCheck(hipFree(dBuf))
  call hipCheck(hipFree(dInd))
  call hipCheck(hipFree(dX))
  call hipCheck(hipFree(dX2))
  call hipCheck(hipFree(dY))
  call hipCheck(hipFree(dY2))
  write(*,*) "PASSED!"

contains

  ! A getter must return the buffer the descriptor was given.
  subroutine same(what, got, expect)
    character(len=*), intent(in) :: what
    type(c_ptr), intent(in) :: got, expect
    if (.not. c_associated(got, expect)) then
      write(*,*) "FAILED! ", what, " returned another pointer"
      call exit(1)
    end if
  end subroutine same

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
end program hipsparse_spvec_test
