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
! rocSPARSE csrcolor in single, single complex and double complex (Fortran 2003)
!
! The double precision routine has its own test. A is the 5-point Laplacian of
! a 3x3 grid (m = 9, symmetric pattern, times 1+i in the complex precisions).
! For each precision csrcolor colors all rows (fraction_to_color = 1) and also
! returns a reordering. The coloring must give different colors to rows joined
! by an off-diagonal nonzero and stay in [0, ncolors), and the reordering must
! be a permutation of 0..m-1.
!!!!!!!!!!!!!!

program rocsparse_csrcolor_variants

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: g = 3, m = g*g, nnz = 5*m - 4*g
  integer(c_int), target :: hRowPtr(m+1), hColInd(nnz)
  real(c_double) :: rVal(nnz)
  type(c_ptr) :: dRowPtr = c_null_ptr, dColInd = c_null_ptr
  integer :: i, j, k, r
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_csrcolor_variants' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_mat_descr(descr))

  ! Build the 3x3 grid Laplacian in CSR (0-based, sorted columns).
  k = 0
  hRowPtr(1) = 0
  do r = 0, m - 1
    i = r / g
    j = mod(r, g)
    if (i > 0) call add(r - g, -1.0d0)
    if (j > 0) call add(r - 1, -1.0d0)
    call add(r, 4.0d0)
    if (j < g - 1) call add(r + 1, -1.0d0)
    if (i < g - 1) call add(r + g, -1.0d0)
    hRowPtr(r+2) = k
  end do

  call hipCheck(hipMalloc(dRowPtr, int(m+1,c_size_t) * 4))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(m+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMalloc(dColInd, int(nnz,c_size_t) * 4))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))

  call run_s()
  call run_c()
  call run_z()

  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dColInd))
  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  write(*,*) "PASSED!"

contains

  subroutine run_s()
    real(c_float), target :: hVal(nnz)
    real(c_float), target :: fraction_to_color
    integer(c_int), target :: ncolors, hColoring(m), hReordering(m)
    type(c_ptr) :: colorInfo, dVal, dColoring, dReordering

    hVal = real(rVal, kind=c_float)
    fraction_to_color = 1.0
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 4))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dColoring, int(m,c_size_t) * 4))
    call hipCheck(hipMalloc(dReordering, int(m,c_size_t) * 4))

    call rocsparseCheck(rocsparse_create_color_info(colorInfo))
    ncolors = -1
    call rocsparseCheck(rocsparse_scsrcolor(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
         c_loc(fraction_to_color), c_loc(ncolors), dColoring, dReordering, colorInfo))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hColoring(1)), dColoring, int(m,c_size_t) * 4, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hReordering(1)), dReordering, int(m,c_size_t) * 4, hipMemcpyDeviceToHost))
    call check_coloring("rocsparse_scsrcolor", ncolors, hColoring, hReordering)
    call rocsparseCheck(rocsparse_destroy_color_info(colorInfo))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dColoring))
    call hipCheck(hipFree(dReordering))
  end subroutine run_s

  subroutine run_c()
    complex(c_float_complex), target :: hVal(nnz)
    real(c_float), target :: fraction_to_color
    integer(c_int), target :: ncolors, hColoring(m), hReordering(m)
    type(c_ptr) :: colorInfo, dVal, dColoring, dReordering

    hVal = cmplx(rVal, rVal, kind=c_float)
    fraction_to_color = 1.0
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 8))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dColoring, int(m,c_size_t) * 4))
    call hipCheck(hipMalloc(dReordering, int(m,c_size_t) * 4))

    call rocsparseCheck(rocsparse_create_color_info(colorInfo))
    ncolors = -1
    call rocsparseCheck(rocsparse_ccsrcolor(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
         c_loc(fraction_to_color), c_loc(ncolors), dColoring, dReordering, colorInfo))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hColoring(1)), dColoring, int(m,c_size_t) * 4, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hReordering(1)), dReordering, int(m,c_size_t) * 4, hipMemcpyDeviceToHost))
    call check_coloring("rocsparse_ccsrcolor", ncolors, hColoring, hReordering)
    call rocsparseCheck(rocsparse_destroy_color_info(colorInfo))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dColoring))
    call hipCheck(hipFree(dReordering))
  end subroutine run_c

  subroutine run_z()
    complex(c_double_complex), target :: hVal(nnz)
    real(c_double), target :: fraction_to_color
    integer(c_int), target :: ncolors, hColoring(m), hReordering(m)
    type(c_ptr) :: colorInfo, dVal, dColoring, dReordering

    hVal = cmplx(rVal, rVal, kind=c_double)
    fraction_to_color = 1.0
    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * 16))
    call hipCheck(hipMemcpy(dVal, c_loc(hVal(1)), int(nnz,c_size_t) * 16, hipMemcpyHostToDevice))
    call hipCheck(hipMalloc(dColoring, int(m,c_size_t) * 4))
    call hipCheck(hipMalloc(dReordering, int(m,c_size_t) * 4))

    call rocsparseCheck(rocsparse_create_color_info(colorInfo))
    ncolors = -1
    call rocsparseCheck(rocsparse_zcsrcolor(handle, m, nnz, descr, dVal, dRowPtr, dColInd, &
         c_loc(fraction_to_color), c_loc(ncolors), dColoring, dReordering, colorInfo))
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(hColoring(1)), dColoring, int(m,c_size_t) * 4, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(hReordering(1)), dReordering, int(m,c_size_t) * 4, hipMemcpyDeviceToHost))
    call check_coloring("rocsparse_zcsrcolor", ncolors, hColoring, hReordering)
    call rocsparseCheck(rocsparse_destroy_color_info(colorInfo))

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dColoring))
    call hipCheck(hipFree(dReordering))
  end subroutine run_z

  subroutine add(col, v)
    integer, intent(in) :: col
    real(c_double), intent(in) :: v

    k = k + 1
    hColInd(k) = col
    rVal(k) = v
  end subroutine add

  ! Colors in [0, ncolors), different across every off-diagonal nonzero,
  ! reordering a permutation of 0..m-1.
  subroutine check_coloring(what, ncolors, coloring, reordering)
    character(*), intent(in) :: what
    integer(c_int), intent(in) :: ncolors, coloring(m), reordering(m)
    integer :: row, p, col
    logical :: seen(m)

    if (ncolors <= 0 .or. ncolors < maxval(coloring) + 1 .or. minval(coloring) < 0) then
      write(*,*) "FAILED! ", what, ": ncolors = ", ncolors, " coloring = ", coloring
      call exit(1)
    end if
    do row = 1, m
      do p = hRowPtr(row) + 1, hRowPtr(row+1)
        col = hColInd(p) + 1
        if (col /= row .and. coloring(row) == coloring(col)) then
          write(*,*) "FAILED! ", what, ": rows ", row, col, " are adjacent and share color ", coloring(row)
          call exit(1)
        end if
      end do
    end do
    seen = .false.
    do row = 1, m
      if (reordering(row) < 0 .or. reordering(row) >= m) then
        write(*,*) "FAILED! ", what, ": reordering = ", reordering
        call exit(1)
      end if
      if (seen(reordering(row) + 1)) then
        write(*,*) "FAILED! ", what, ": reordering is not a permutation: ", reordering
        call exit(1)
      end if
      seen(reordering(row) + 1) = .true.
    end do
  end subroutine check_coloring

end program rocsparse_csrcolor_variants
