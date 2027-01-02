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
! rocSPARSE BSR matrix multiplication in every precision (Fortran 2003)
!
! For s, d, c and z: C = alpha*A*A for a block upper triangular 2x2 block
! matrix A of 2x2 blocks (row direction, small integer (complex) entries),
! alpha = 2 and beta null (no D term). rocsparse_Xbsrgemm_buffer_size gives
! the workspace, rocsparse_bsrgemm_nnzb the row pointers and the 3 blocks of
! C, rocsparse_Xbsrgemm its column indices and values, checked against the
! dense product computed on the host.
!!!!!!!!!!!!!!

program rocsparse_bsrgemm_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  type(c_ptr) :: handle = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_bsrgemm_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call run_s(handle)
  call run_d(handle)
  call run_c(handle)
  call run_z(handle)
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  write(*,*) "PASSED!"

contains

  ! Fails when the relative error of entry i is above tol.
  subroutine check(what, i, err, tol)
    character(*), intent(in) :: what
    integer, intent(in) :: i
    real(c_double), intent(in) :: err, tol

    if (err > tol) then
      write(*,*) "FAILED! ", what, ": entry ", i, " relative error ", err
      call exit(1)
    end if
  end subroutine check

  ! Fails when an integer output differs from the expected value.
  subroutine checki(what, i, got, expected)
    character(*), intent(in) :: what
    integer, intent(in) :: i
    integer(c_int), intent(in) :: got, expected

    if (got /= expected) then
      write(*,*) "FAILED! ", what, ": entry ", i, " is ", got, " expected ", expected
      call exit(1)
    end if
  end subroutine checki

  ! C = alpha*A*A through sbsrgemm_buffer_size, bsrgemm_nnzb and sbsrgemm.
  subroutine run_s(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_float
    integer(c_int), parameter :: mb = 2, bd = 2, nnzb = 3
    integer(c_size_t), parameter :: es = 4
    real(c_double), parameter :: tol = 1.0d-4
    integer(c_int), target :: hrp(mb+1), hci(nnzb), hrpC(mb+1), hciC(nnzb), nnzbC
    integer(c_int) :: brow(nnzb), iv(nnzb*bd*bd)
    real(wp), target :: hA(nnzb*bd*bd), hC(nnzb*bd*bd), alpha
    real(wp) :: Ad(mb*bd, mb*bd), Ed(mb*bd, mb*bd), e
    type(c_ptr) :: descrA = c_null_ptr, descrB = c_null_ptr, descrC = c_null_ptr, info = c_null_ptr
    type(c_ptr) :: drp = c_null_ptr, dci = c_null_ptr, dval = c_null_ptr
    type(c_ptr) :: drpC = c_null_ptr, dciC = c_null_ptr, dvalC = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: i, k, r, c

    ! Block upper triangular A with blocks (0,0), (0,1), (1,1), stored row by row in each block.
    ! A*A has the same block structure.
    hrp = (/0, 2, 3/)
    hci = (/0, 1, 1/)
    brow = (/0, 0, 1/)
    iv = (/1, 2, 0, 1, 1, 0, 2, 1, 3, 1, 0, 1/)
    do i = 1, nnzb*bd*bd
      hA(i) = real(iv(i), wp)
    end do
    alpha = real(2, wp)
    Ad = real(0, wp)
    do k = 1, nnzb
      do r = 0, bd - 1
        do c = 0, bd - 1
          Ad(brow(k)*bd + r + 1, hci(k)*bd + c + 1) = hA((k-1)*bd*bd + r*bd + c + 1)
        end do
      end do
    end do
    Ed = alpha*matmul(Ad, Ad)

    call rocsparseCheck(rocsparse_create_mat_descr(descrA))
    call rocsparseCheck(rocsparse_create_mat_descr(descrB))
    call rocsparseCheck(rocsparse_create_mat_descr(descrC))
    call rocsparseCheck(rocsparse_create_mat_info(info))

    call hipCheck(hipMalloc(drp, (mb+1)*4_c_size_t))
    call hipCheck(hipMalloc(dci, nnzb*4_c_size_t))
    call hipCheck(hipMalloc(dval, nnzb*bd*bd*es))
    call hipCheck(hipMalloc(drpC, (mb+1)*4_c_size_t))
    call hipCheck(hipMemcpy(drp, c_loc(hrp(1)), (mb+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dci, c_loc(hci(1)), nnzb*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dval, c_loc(hA(1)), nnzb*bd*bd*es, hipMemcpyHostToDevice))

    ! beta is null: no D term, C = alpha*A*B with B = A
    call rocsparseCheck(rocsparse_sbsrgemm_buffer_size(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, mb, mb, bd, c_loc(alpha), descrA, nnzb, drp, dci, descrB, nnzb, drp, dci, &
         c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, info, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))

    call rocsparseCheck(rocsparse_bsrgemm_nnzb(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, mb, mb, bd, descrA, nnzb, drp, dci, descrB, nnzb, drp, dci, &
         c_null_ptr, 0, c_null_ptr, c_null_ptr, descrC, drpC, c_loc(nnzbC), info, dbuf))
    call checki("rocsparse_bsrgemm_nnzb nnzb_C", 1, nnzbC, nnzb)
    call hipCheck(hipMalloc(dciC, nnzb*4_c_size_t))
    call hipCheck(hipMalloc(dvalC, nnzb*bd*bd*es))

    call rocsparseCheck(rocsparse_sbsrgemm(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, mb, mb, bd, c_loc(alpha), descrA, nnzb, dval, drp, dci, &
         descrB, nnzb, dval, drp, dci, c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, c_null_ptr, &
         descrC, dvalC, drpC, dciC, info, dbuf))
    call hipCheck(hipDeviceSynchronize())

    call hipCheck(hipMemcpy(c_loc(hrpC(1)), drpC, (mb+1)*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hciC(1)), dciC, nnzb*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hC(1)), dvalC, nnzb*bd*bd*es, hipMemcpyDeviceToHost))
    do i = 1, mb + 1
      call checki("rocsparse_bsrgemm_nnzb row_ptr_C", i, hrpC(i), hrp(i))
    end do
    do k = 1, nnzb
      call checki("rocsparse_sbsrgemm col_ind_C", k, hciC(k), hci(k))
      do r = 0, bd - 1
        do c = 0, bd - 1
          i = (k-1)*bd*bd + r*bd + c + 1
          e = Ed(brow(k)*bd + r + 1, hci(k)*bd + c + 1)
          call check("rocsparse_sbsrgemm", i, real(abs(hC(i) - e) / max(1.0_wp, abs(e)), c_double), tol)
        end do
      end do
    end do

    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(drp))
    call hipCheck(hipFree(dci))
    call hipCheck(hipFree(dval))
    call hipCheck(hipFree(drpC))
    call hipCheck(hipFree(dciC))
    call hipCheck(hipFree(dvalC))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrB))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  end subroutine run_s

  ! C = alpha*A*A through dbsrgemm_buffer_size, bsrgemm_nnzb and dbsrgemm.
  subroutine run_d(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_double
    integer(c_int), parameter :: mb = 2, bd = 2, nnzb = 3
    integer(c_size_t), parameter :: es = 8
    real(c_double), parameter :: tol = 1.0d-10
    integer(c_int), target :: hrp(mb+1), hci(nnzb), hrpC(mb+1), hciC(nnzb), nnzbC
    integer(c_int) :: brow(nnzb), iv(nnzb*bd*bd)
    real(wp), target :: hA(nnzb*bd*bd), hC(nnzb*bd*bd), alpha
    real(wp) :: Ad(mb*bd, mb*bd), Ed(mb*bd, mb*bd), e
    type(c_ptr) :: descrA = c_null_ptr, descrB = c_null_ptr, descrC = c_null_ptr, info = c_null_ptr
    type(c_ptr) :: drp = c_null_ptr, dci = c_null_ptr, dval = c_null_ptr
    type(c_ptr) :: drpC = c_null_ptr, dciC = c_null_ptr, dvalC = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: i, k, r, c

    ! Block upper triangular A with blocks (0,0), (0,1), (1,1), stored row by row in each block.
    ! A*A has the same block structure.
    hrp = (/0, 2, 3/)
    hci = (/0, 1, 1/)
    brow = (/0, 0, 1/)
    iv = (/1, 2, 0, 1, 1, 0, 2, 1, 3, 1, 0, 1/)
    do i = 1, nnzb*bd*bd
      hA(i) = real(iv(i), wp)
    end do
    alpha = real(2, wp)
    Ad = real(0, wp)
    do k = 1, nnzb
      do r = 0, bd - 1
        do c = 0, bd - 1
          Ad(brow(k)*bd + r + 1, hci(k)*bd + c + 1) = hA((k-1)*bd*bd + r*bd + c + 1)
        end do
      end do
    end do
    Ed = alpha*matmul(Ad, Ad)

    call rocsparseCheck(rocsparse_create_mat_descr(descrA))
    call rocsparseCheck(rocsparse_create_mat_descr(descrB))
    call rocsparseCheck(rocsparse_create_mat_descr(descrC))
    call rocsparseCheck(rocsparse_create_mat_info(info))

    call hipCheck(hipMalloc(drp, (mb+1)*4_c_size_t))
    call hipCheck(hipMalloc(dci, nnzb*4_c_size_t))
    call hipCheck(hipMalloc(dval, nnzb*bd*bd*es))
    call hipCheck(hipMalloc(drpC, (mb+1)*4_c_size_t))
    call hipCheck(hipMemcpy(drp, c_loc(hrp(1)), (mb+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dci, c_loc(hci(1)), nnzb*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dval, c_loc(hA(1)), nnzb*bd*bd*es, hipMemcpyHostToDevice))

    ! beta is null: no D term, C = alpha*A*B with B = A
    call rocsparseCheck(rocsparse_dbsrgemm_buffer_size(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, mb, mb, bd, c_loc(alpha), descrA, nnzb, drp, dci, descrB, nnzb, drp, dci, &
         c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, info, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))

    call rocsparseCheck(rocsparse_bsrgemm_nnzb(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, mb, mb, bd, descrA, nnzb, drp, dci, descrB, nnzb, drp, dci, &
         c_null_ptr, 0, c_null_ptr, c_null_ptr, descrC, drpC, c_loc(nnzbC), info, dbuf))
    call checki("rocsparse_bsrgemm_nnzb nnzb_C", 1, nnzbC, nnzb)
    call hipCheck(hipMalloc(dciC, nnzb*4_c_size_t))
    call hipCheck(hipMalloc(dvalC, nnzb*bd*bd*es))

    call rocsparseCheck(rocsparse_dbsrgemm(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, mb, mb, bd, c_loc(alpha), descrA, nnzb, dval, drp, dci, &
         descrB, nnzb, dval, drp, dci, c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, c_null_ptr, &
         descrC, dvalC, drpC, dciC, info, dbuf))
    call hipCheck(hipDeviceSynchronize())

    call hipCheck(hipMemcpy(c_loc(hrpC(1)), drpC, (mb+1)*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hciC(1)), dciC, nnzb*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hC(1)), dvalC, nnzb*bd*bd*es, hipMemcpyDeviceToHost))
    do i = 1, mb + 1
      call checki("rocsparse_bsrgemm_nnzb row_ptr_C", i, hrpC(i), hrp(i))
    end do
    do k = 1, nnzb
      call checki("rocsparse_dbsrgemm col_ind_C", k, hciC(k), hci(k))
      do r = 0, bd - 1
        do c = 0, bd - 1
          i = (k-1)*bd*bd + r*bd + c + 1
          e = Ed(brow(k)*bd + r + 1, hci(k)*bd + c + 1)
          call check("rocsparse_dbsrgemm", i, real(abs(hC(i) - e) / max(1.0_wp, abs(e)), c_double), tol)
        end do
      end do
    end do

    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(drp))
    call hipCheck(hipFree(dci))
    call hipCheck(hipFree(dval))
    call hipCheck(hipFree(drpC))
    call hipCheck(hipFree(dciC))
    call hipCheck(hipFree(dvalC))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrB))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  end subroutine run_d

  ! C = alpha*A*A through cbsrgemm_buffer_size, bsrgemm_nnzb and cbsrgemm.
  subroutine run_c(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_float
    integer(c_int), parameter :: mb = 2, bd = 2, nnzb = 3
    integer(c_size_t), parameter :: es = 8
    real(c_double), parameter :: tol = 1.0d-4
    integer(c_int), target :: hrp(mb+1), hci(nnzb), hrpC(mb+1), hciC(nnzb), nnzbC
    integer(c_int) :: brow(nnzb), iv(nnzb*bd*bd)
    complex(wp), target :: hA(nnzb*bd*bd), hC(nnzb*bd*bd), alpha
    complex(wp) :: Ad(mb*bd, mb*bd), Ed(mb*bd, mb*bd), e
    type(c_ptr) :: descrA = c_null_ptr, descrB = c_null_ptr, descrC = c_null_ptr, info = c_null_ptr
    type(c_ptr) :: drp = c_null_ptr, dci = c_null_ptr, dval = c_null_ptr
    type(c_ptr) :: drpC = c_null_ptr, dciC = c_null_ptr, dvalC = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: i, k, r, c

    ! Block upper triangular A with blocks (0,0), (0,1), (1,1), stored row by row in each block.
    ! A*A has the same block structure.
    hrp = (/0, 2, 3/)
    hci = (/0, 1, 1/)
    brow = (/0, 0, 1/)
    iv = (/1, 2, 0, 1, 1, 0, 2, 1, 3, 1, 0, 1/)
    do i = 1, nnzb*bd*bd
      hA(i) = cmplx(iv(i), 1 - iv(i), wp)
    end do
    alpha = cmplx(2, 0, wp)
    Ad = cmplx(0, 0, wp)
    do k = 1, nnzb
      do r = 0, bd - 1
        do c = 0, bd - 1
          Ad(brow(k)*bd + r + 1, hci(k)*bd + c + 1) = hA((k-1)*bd*bd + r*bd + c + 1)
        end do
      end do
    end do
    Ed = alpha*matmul(Ad, Ad)

    call rocsparseCheck(rocsparse_create_mat_descr(descrA))
    call rocsparseCheck(rocsparse_create_mat_descr(descrB))
    call rocsparseCheck(rocsparse_create_mat_descr(descrC))
    call rocsparseCheck(rocsparse_create_mat_info(info))

    call hipCheck(hipMalloc(drp, (mb+1)*4_c_size_t))
    call hipCheck(hipMalloc(dci, nnzb*4_c_size_t))
    call hipCheck(hipMalloc(dval, nnzb*bd*bd*es))
    call hipCheck(hipMalloc(drpC, (mb+1)*4_c_size_t))
    call hipCheck(hipMemcpy(drp, c_loc(hrp(1)), (mb+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dci, c_loc(hci(1)), nnzb*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dval, c_loc(hA(1)), nnzb*bd*bd*es, hipMemcpyHostToDevice))

    ! beta is null: no D term, C = alpha*A*B with B = A
    call rocsparseCheck(rocsparse_cbsrgemm_buffer_size(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, mb, mb, bd, c_loc(alpha), descrA, nnzb, drp, dci, descrB, nnzb, drp, dci, &
         c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, info, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))

    call rocsparseCheck(rocsparse_bsrgemm_nnzb(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, mb, mb, bd, descrA, nnzb, drp, dci, descrB, nnzb, drp, dci, &
         c_null_ptr, 0, c_null_ptr, c_null_ptr, descrC, drpC, c_loc(nnzbC), info, dbuf))
    call checki("rocsparse_bsrgemm_nnzb nnzb_C", 1, nnzbC, nnzb)
    call hipCheck(hipMalloc(dciC, nnzb*4_c_size_t))
    call hipCheck(hipMalloc(dvalC, nnzb*bd*bd*es))

    call rocsparseCheck(rocsparse_cbsrgemm(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, mb, mb, bd, c_loc(alpha), descrA, nnzb, dval, drp, dci, &
         descrB, nnzb, dval, drp, dci, c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, c_null_ptr, &
         descrC, dvalC, drpC, dciC, info, dbuf))
    call hipCheck(hipDeviceSynchronize())

    call hipCheck(hipMemcpy(c_loc(hrpC(1)), drpC, (mb+1)*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hciC(1)), dciC, nnzb*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hC(1)), dvalC, nnzb*bd*bd*es, hipMemcpyDeviceToHost))
    do i = 1, mb + 1
      call checki("rocsparse_bsrgemm_nnzb row_ptr_C", i, hrpC(i), hrp(i))
    end do
    do k = 1, nnzb
      call checki("rocsparse_cbsrgemm col_ind_C", k, hciC(k), hci(k))
      do r = 0, bd - 1
        do c = 0, bd - 1
          i = (k-1)*bd*bd + r*bd + c + 1
          e = Ed(brow(k)*bd + r + 1, hci(k)*bd + c + 1)
          call check("rocsparse_cbsrgemm", i, real(abs(hC(i) - e) / max(1.0_wp, abs(e)), c_double), tol)
        end do
      end do
    end do

    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(drp))
    call hipCheck(hipFree(dci))
    call hipCheck(hipFree(dval))
    call hipCheck(hipFree(drpC))
    call hipCheck(hipFree(dciC))
    call hipCheck(hipFree(dvalC))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrB))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  end subroutine run_c

  ! C = alpha*A*A through zbsrgemm_buffer_size, bsrgemm_nnzb and zbsrgemm.
  subroutine run_z(handle)
    type(c_ptr), intent(in) :: handle
    integer, parameter :: wp = c_double
    integer(c_int), parameter :: mb = 2, bd = 2, nnzb = 3
    integer(c_size_t), parameter :: es = 16
    real(c_double), parameter :: tol = 1.0d-10
    integer(c_int), target :: hrp(mb+1), hci(nnzb), hrpC(mb+1), hciC(nnzb), nnzbC
    integer(c_int) :: brow(nnzb), iv(nnzb*bd*bd)
    complex(wp), target :: hA(nnzb*bd*bd), hC(nnzb*bd*bd), alpha
    complex(wp) :: Ad(mb*bd, mb*bd), Ed(mb*bd, mb*bd), e
    type(c_ptr) :: descrA = c_null_ptr, descrB = c_null_ptr, descrC = c_null_ptr, info = c_null_ptr
    type(c_ptr) :: drp = c_null_ptr, dci = c_null_ptr, dval = c_null_ptr
    type(c_ptr) :: drpC = c_null_ptr, dciC = c_null_ptr, dvalC = c_null_ptr, dbuf = c_null_ptr
    integer(c_size_t), target :: bsize
    integer :: i, k, r, c

    ! Block upper triangular A with blocks (0,0), (0,1), (1,1), stored row by row in each block.
    ! A*A has the same block structure.
    hrp = (/0, 2, 3/)
    hci = (/0, 1, 1/)
    brow = (/0, 0, 1/)
    iv = (/1, 2, 0, 1, 1, 0, 2, 1, 3, 1, 0, 1/)
    do i = 1, nnzb*bd*bd
      hA(i) = cmplx(iv(i), 1 - iv(i), wp)
    end do
    alpha = cmplx(2, 0, wp)
    Ad = cmplx(0, 0, wp)
    do k = 1, nnzb
      do r = 0, bd - 1
        do c = 0, bd - 1
          Ad(brow(k)*bd + r + 1, hci(k)*bd + c + 1) = hA((k-1)*bd*bd + r*bd + c + 1)
        end do
      end do
    end do
    Ed = alpha*matmul(Ad, Ad)

    call rocsparseCheck(rocsparse_create_mat_descr(descrA))
    call rocsparseCheck(rocsparse_create_mat_descr(descrB))
    call rocsparseCheck(rocsparse_create_mat_descr(descrC))
    call rocsparseCheck(rocsparse_create_mat_info(info))

    call hipCheck(hipMalloc(drp, (mb+1)*4_c_size_t))
    call hipCheck(hipMalloc(dci, nnzb*4_c_size_t))
    call hipCheck(hipMalloc(dval, nnzb*bd*bd*es))
    call hipCheck(hipMalloc(drpC, (mb+1)*4_c_size_t))
    call hipCheck(hipMemcpy(drp, c_loc(hrp(1)), (mb+1)*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dci, c_loc(hci(1)), nnzb*4_c_size_t, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(dval, c_loc(hA(1)), nnzb*bd*bd*es, hipMemcpyHostToDevice))

    ! beta is null: no D term, C = alpha*A*B with B = A
    call rocsparseCheck(rocsparse_zbsrgemm_buffer_size(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, mb, mb, bd, c_loc(alpha), descrA, nnzb, drp, dci, descrB, nnzb, drp, dci, &
         c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, info, c_loc(bsize)))
    call hipCheck(hipMalloc(dbuf, max(bsize, 1_c_size_t)))

    call rocsparseCheck(rocsparse_bsrgemm_nnzb(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, mb, mb, bd, descrA, nnzb, drp, dci, descrB, nnzb, drp, dci, &
         c_null_ptr, 0, c_null_ptr, c_null_ptr, descrC, drpC, c_loc(nnzbC), info, dbuf))
    call checki("rocsparse_bsrgemm_nnzb nnzb_C", 1, nnzbC, nnzb)
    call hipCheck(hipMalloc(dciC, nnzb*4_c_size_t))
    call hipCheck(hipMalloc(dvalC, nnzb*bd*bd*es))

    call rocsparseCheck(rocsparse_zbsrgemm(handle, rocsparse_direction_row, rocsparse_operation_none, &
         rocsparse_operation_none, mb, mb, mb, bd, c_loc(alpha), descrA, nnzb, dval, drp, dci, &
         descrB, nnzb, dval, drp, dci, c_null_ptr, c_null_ptr, 0, c_null_ptr, c_null_ptr, c_null_ptr, &
         descrC, dvalC, drpC, dciC, info, dbuf))
    call hipCheck(hipDeviceSynchronize())

    call hipCheck(hipMemcpy(c_loc(hrpC(1)), drpC, (mb+1)*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hciC(1)), dciC, nnzb*4_c_size_t, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hC(1)), dvalC, nnzb*bd*bd*es, hipMemcpyDeviceToHost))
    do i = 1, mb + 1
      call checki("rocsparse_bsrgemm_nnzb row_ptr_C", i, hrpC(i), hrp(i))
    end do
    do k = 1, nnzb
      call checki("rocsparse_zbsrgemm col_ind_C", k, hciC(k), hci(k))
      do r = 0, bd - 1
        do c = 0, bd - 1
          i = (k-1)*bd*bd + r*bd + c + 1
          e = Ed(brow(k)*bd + r + 1, hci(k)*bd + c + 1)
          call check("rocsparse_zbsrgemm", i, real(abs(hC(i) - e) / max(1.0_wp, abs(e)), c_double), tol)
        end do
      end do
    end do

    call hipCheck(hipFree(dbuf))
    call hipCheck(hipFree(drp))
    call hipCheck(hipFree(dci))
    call hipCheck(hipFree(dval))
    call hipCheck(hipFree(drpC))
    call hipCheck(hipFree(dciC))
    call hipCheck(hipFree(dvalC))
    call rocsparseCheck(rocsparse_destroy_mat_info(info))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrC))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrB))
    call rocsparseCheck(rocsparse_destroy_mat_descr(descrA))
  end subroutine run_z

end program rocsparse_bsrgemm_variants
