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
! rocSPARSE CSR compression in every precision (Fortran 2003)
!
! For s, d, c and z, compresses the 3x3 CSR matrix
!
!   A = [ 1    0.25 2 ]
!       [ 0    0.25 0 ]      (complex: large entries k + k*i, small 0.25 + 0i)
!       [ 3    0    4 ]
!
! with tolerance 0.5: Xnnz_compress must count (2,0,2) entries per row and 4 in
! total, and Xcsr2csr_compress must return row_ptr (0,2,2,4), col_ind (0,2,0,2)
! and the values 1, 2, 3, 4.
!!!!!!!!!!!!!!

program rocsparse_compress_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: m = 3, n = 3, nnzA = 6, nnzC = 4
  integer(c_int), target :: hRowA(4) = (/0, 3, 4, 6/), hColA(6) = (/0, 1, 2, 1, 0, 2/)
  integer(c_int), parameter :: expPerRow(3) = (/2, 0, 2/)
  integer(c_int), parameter :: expRowC(4) = (/0, 2, 2, 4/), expColC(4) = (/0, 2, 0, 2/)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr
  type(c_ptr) :: dRowA = c_null_ptr, dColA = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_compress_variants' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(dRowA, int((m+1)*4, c_size_t)))
  call hipCheck(hipMalloc(dColA, int(nnzA*4, c_size_t)))
  call hipCheck(hipMemcpy(dRowA, c_loc(hRowA(1)), int((m+1)*4, c_size_t), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dColA, c_loc(hColA(1)), int(nnzA*4, c_size_t), hipMemcpyHostToDevice))
  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(descr))

  call run_s()
  call run_d()
  call run_c()
  call run_z()

  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dColA))
  call hipCheck(hipFree(dRowA))

  write(*,*) "PASSED!"

contains

  subroutine check_int(what, got, expected, k)
    character(*), intent(in) :: what
    integer, intent(in) :: k
    integer(c_int), intent(in) :: got(k), expected(k)
    integer :: i

    do i = 1, k
      if (got(i) /= expected(i)) then
        write(*,*) "FAILED! ", what, "(", i, ") = ", got(i), " expected ", expected(i)
        call exit(1)
      end if
    end do
  end subroutine check_int

  subroutine run_s()
    real(c_float), target :: hValA(6), hValC(4), hExp(4)
    integer(c_int), target :: hPerRow(3), hRowC(4), hColC(4)
    integer(c_int), target :: nnzOut
    type(c_ptr) :: dValA, dPerRow, dValC, dRowC, dColC
    integer :: i

    hExp(1) = real(1, c_float)
    hExp(2) = real(2, c_float)
    hExp(3) = real(3, c_float)
    hExp(4) = real(4, c_float)
    hValA(1) = hExp(1)
    hValA(2) = real(0.25, c_float)
    hValA(3) = hExp(2)
    hValA(4) = real(0.25, c_float)
    hValA(5) = hExp(3)
    hValA(6) = hExp(4)

    call hipCheck(hipMalloc(dValA, int(nnzA*4, c_size_t)))
    call hipCheck(hipMalloc(dPerRow, int(m*4, c_size_t)))
    call hipCheck(hipMalloc(dValC, int(nnzC*4, c_size_t)))
    call hipCheck(hipMalloc(dRowC, int((m+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dColC, int(nnzC*4, c_size_t)))
    call hipCheck(hipMemcpy(dValA, c_loc(hValA(1)), int(nnzA*4, c_size_t), hipMemcpyHostToDevice))

    nnzOut = -1
    call rocsparseCheck(rocsparse_snnz_compress(handle, m, descr, dValA, dRowA, dPerRow, c_loc(nnzOut), &
         0.5_c_float))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hPerRow(1)), dPerRow, int(m*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("snnz_compress per row", hPerRow, expPerRow, 3)
    if (nnzOut /= nnzC) then
      write(*,*) "FAILED! snnz_compress total ", nnzOut, " expected ", nnzC
      call exit(1)
    end if

    call rocsparseCheck(rocsparse_scsr2csr_compress(handle, m, n, descr, dValA, dRowA, dColA, nnzA, dPerRow, &
         dValC, dRowC, dColC, 0.5_c_float))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hValC(1)), dValC, int(nnzC*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hRowC(1)), dRowC, int((m+1)*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hColC(1)), dColC, int(nnzC*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("scsr2csr_compress row_ptr", hRowC, expRowC, 4)
    call check_int("scsr2csr_compress col_ind", hColC, expColC, 4)
    do i = 1, nnzC
      if (abs(hValC(i) - hExp(i)) > 1.0e-5) then
        write(*,*) "FAILED! scsr2csr_compress wrong value at ", i
        call exit(1)
      end if
    end do

    call hipCheck(hipFree(dColC))
    call hipCheck(hipFree(dRowC))
    call hipCheck(hipFree(dValC))
    call hipCheck(hipFree(dPerRow))
    call hipCheck(hipFree(dValA))
  end subroutine run_s

  subroutine run_d()
    real(c_double), target :: hValA(6), hValC(4), hExp(4)
    integer(c_int), target :: hPerRow(3), hRowC(4), hColC(4)
    integer(c_int), target :: nnzOut
    type(c_ptr) :: dValA, dPerRow, dValC, dRowC, dColC
    integer :: i

    hExp(1) = real(1, c_double)
    hExp(2) = real(2, c_double)
    hExp(3) = real(3, c_double)
    hExp(4) = real(4, c_double)
    hValA(1) = hExp(1)
    hValA(2) = real(0.25, c_double)
    hValA(3) = hExp(2)
    hValA(4) = real(0.25, c_double)
    hValA(5) = hExp(3)
    hValA(6) = hExp(4)

    call hipCheck(hipMalloc(dValA, int(nnzA*8, c_size_t)))
    call hipCheck(hipMalloc(dPerRow, int(m*4, c_size_t)))
    call hipCheck(hipMalloc(dValC, int(nnzC*8, c_size_t)))
    call hipCheck(hipMalloc(dRowC, int((m+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dColC, int(nnzC*4, c_size_t)))
    call hipCheck(hipMemcpy(dValA, c_loc(hValA(1)), int(nnzA*8, c_size_t), hipMemcpyHostToDevice))

    nnzOut = -1
    call rocsparseCheck(rocsparse_dnnz_compress(handle, m, descr, dValA, dRowA, dPerRow, c_loc(nnzOut), &
         0.5_c_double))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hPerRow(1)), dPerRow, int(m*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("dnnz_compress per row", hPerRow, expPerRow, 3)
    if (nnzOut /= nnzC) then
      write(*,*) "FAILED! dnnz_compress total ", nnzOut, " expected ", nnzC
      call exit(1)
    end if

    call rocsparseCheck(rocsparse_dcsr2csr_compress(handle, m, n, descr, dValA, dRowA, dColA, nnzA, dPerRow, &
         dValC, dRowC, dColC, 0.5_c_double))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hValC(1)), dValC, int(nnzC*8, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hRowC(1)), dRowC, int((m+1)*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hColC(1)), dColC, int(nnzC*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("dcsr2csr_compress row_ptr", hRowC, expRowC, 4)
    call check_int("dcsr2csr_compress col_ind", hColC, expColC, 4)
    do i = 1, nnzC
      if (abs(hValC(i) - hExp(i)) > 1.0d-12) then
        write(*,*) "FAILED! dcsr2csr_compress wrong value at ", i
        call exit(1)
      end if
    end do

    call hipCheck(hipFree(dColC))
    call hipCheck(hipFree(dRowC))
    call hipCheck(hipFree(dValC))
    call hipCheck(hipFree(dPerRow))
    call hipCheck(hipFree(dValA))
  end subroutine run_d

  subroutine run_c()
    complex(c_float_complex), target :: hValA(6), hValC(4), hExp(4)
    integer(c_int), target :: hPerRow(3), hRowC(4), hColC(4)
    integer(c_int), target :: nnzOut
    type(c_ptr) :: dValA, dPerRow, dValC, dRowC, dColC
    integer :: i

    hExp(1) = cmplx(1, 1, c_float)
    hExp(2) = cmplx(2, 2, c_float)
    hExp(3) = cmplx(3, 3, c_float)
    hExp(4) = cmplx(4, 4, c_float)
    hValA(1) = hExp(1)
    hValA(2) = cmplx(0.25, 0.0, c_float)
    hValA(3) = hExp(2)
    hValA(4) = cmplx(0.25, 0.0, c_float)
    hValA(5) = hExp(3)
    hValA(6) = hExp(4)

    call hipCheck(hipMalloc(dValA, int(nnzA*8, c_size_t)))
    call hipCheck(hipMalloc(dPerRow, int(m*4, c_size_t)))
    call hipCheck(hipMalloc(dValC, int(nnzC*8, c_size_t)))
    call hipCheck(hipMalloc(dRowC, int((m+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dColC, int(nnzC*4, c_size_t)))
    call hipCheck(hipMemcpy(dValA, c_loc(hValA(1)), int(nnzA*8, c_size_t), hipMemcpyHostToDevice))

    nnzOut = -1
    call rocsparseCheck(rocsparse_cnnz_compress(handle, m, descr, dValA, dRowA, dPerRow, c_loc(nnzOut), &
         cmplx(0.5, 0.0, c_float)))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hPerRow(1)), dPerRow, int(m*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("cnnz_compress per row", hPerRow, expPerRow, 3)
    if (nnzOut /= nnzC) then
      write(*,*) "FAILED! cnnz_compress total ", nnzOut, " expected ", nnzC
      call exit(1)
    end if

    call rocsparseCheck(rocsparse_ccsr2csr_compress(handle, m, n, descr, dValA, dRowA, dColA, nnzA, dPerRow, &
         dValC, dRowC, dColC, cmplx(0.5, 0.0, c_float)))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hValC(1)), dValC, int(nnzC*8, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hRowC(1)), dRowC, int((m+1)*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hColC(1)), dColC, int(nnzC*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("ccsr2csr_compress row_ptr", hRowC, expRowC, 4)
    call check_int("ccsr2csr_compress col_ind", hColC, expColC, 4)
    do i = 1, nnzC
      if (abs(hValC(i) - hExp(i)) > 1.0e-5) then
        write(*,*) "FAILED! ccsr2csr_compress wrong value at ", i
        call exit(1)
      end if
    end do

    call hipCheck(hipFree(dColC))
    call hipCheck(hipFree(dRowC))
    call hipCheck(hipFree(dValC))
    call hipCheck(hipFree(dPerRow))
    call hipCheck(hipFree(dValA))
  end subroutine run_c

  subroutine run_z()
    complex(c_double_complex), target :: hValA(6), hValC(4), hExp(4)
    integer(c_int), target :: hPerRow(3), hRowC(4), hColC(4)
    integer(c_int), target :: nnzOut
    type(c_ptr) :: dValA, dPerRow, dValC, dRowC, dColC
    integer :: i

    hExp(1) = cmplx(1, 1, c_double)
    hExp(2) = cmplx(2, 2, c_double)
    hExp(3) = cmplx(3, 3, c_double)
    hExp(4) = cmplx(4, 4, c_double)
    hValA(1) = hExp(1)
    hValA(2) = cmplx(0.25, 0.0, c_double)
    hValA(3) = hExp(2)
    hValA(4) = cmplx(0.25, 0.0, c_double)
    hValA(5) = hExp(3)
    hValA(6) = hExp(4)

    call hipCheck(hipMalloc(dValA, int(nnzA*16, c_size_t)))
    call hipCheck(hipMalloc(dPerRow, int(m*4, c_size_t)))
    call hipCheck(hipMalloc(dValC, int(nnzC*16, c_size_t)))
    call hipCheck(hipMalloc(dRowC, int((m+1)*4, c_size_t)))
    call hipCheck(hipMalloc(dColC, int(nnzC*4, c_size_t)))
    call hipCheck(hipMemcpy(dValA, c_loc(hValA(1)), int(nnzA*16, c_size_t), hipMemcpyHostToDevice))

    nnzOut = -1
    call rocsparseCheck(rocsparse_znnz_compress(handle, m, descr, dValA, dRowA, dPerRow, c_loc(nnzOut), &
         cmplx(0.5d0, 0.0d0, c_double)))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hPerRow(1)), dPerRow, int(m*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("znnz_compress per row", hPerRow, expPerRow, 3)
    if (nnzOut /= nnzC) then
      write(*,*) "FAILED! znnz_compress total ", nnzOut, " expected ", nnzC
      call exit(1)
    end if

    call rocsparseCheck(rocsparse_zcsr2csr_compress(handle, m, n, descr, dValA, dRowA, dColA, nnzA, dPerRow, &
         dValC, dRowC, dColC, cmplx(0.5d0, 0.0d0, c_double)))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hValC(1)), dValC, int(nnzC*16, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hRowC(1)), dRowC, int((m+1)*4, c_size_t), hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hColC(1)), dColC, int(nnzC*4, c_size_t), hipMemcpyDeviceToHost))
    call check_int("zcsr2csr_compress row_ptr", hRowC, expRowC, 4)
    call check_int("zcsr2csr_compress col_ind", hColC, expColC, 4)
    do i = 1, nnzC
      if (abs(hValC(i) - hExp(i)) > 1.0d-12) then
        write(*,*) "FAILED! zcsr2csr_compress wrong value at ", i
        call exit(1)
      end if
    end do

    call hipCheck(hipFree(dColC))
    call hipCheck(hipFree(dRowC))
    call hipCheck(hipFree(dValC))
    call hipCheck(hipFree(dPerRow))
    call hipCheck(hipFree(dValA))
  end subroutine run_z

end program rocsparse_compress_variants
