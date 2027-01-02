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
! rocSPARSE generic level 1 routines (Fortran 2003)
!
! A sparse vector descriptor x (size 5, entries at 0, 2, 4) and a dense vector
! descriptor y (size 5) in double precision. Before each routine the values
! are reset to x = (1,2,3) and y = (1,2,3,4,5), and the results are checked on
! the host:
!   gather   x = y(ind)                         -> x = (1,3,5)
!   scatter  y(ind) = x                         -> y = (1,2,2,4,3)
!   rot      c = 0, s = 1: x = y(ind), y(ind) = -x
!   axpby    y = 2*x + 1*y                      -> y = (3,2,7,4,11)
!   spvv     x . y = 1 + 6 + 15 = 22, buffer size query then compute
!!!!!!!!!!!!!!

program rocsparse_generic_level1_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int64_t), parameter :: n = 5, nnz = 3
  integer(c_int), target :: h_ind(3) = (/0, 2, 4/)
  real(c_double), target :: h_x(3), h_y(5)
  real(c_double), target :: alpha, beta, c, s, res
  real(c_double) :: ex(3), ey(5)
  integer(c_size_t), target :: buf_size
  type(c_ptr) :: handle = c_null_ptr, x = c_null_ptr, y = c_null_ptr
  type(c_ptr) :: d_ind = c_null_ptr, d_x = c_null_ptr, d_y = c_null_ptr, d_buf = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_generic_level1_test' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(d_ind, int(nnz, c_size_t) * 4))
  call hipCheck(hipMalloc(d_x, int(nnz, c_size_t) * 8))
  call hipCheck(hipMalloc(d_y, int(n, c_size_t) * 8))
  call hipCheck(hipMemcpy(d_ind, c_loc(h_ind(1)), int(nnz, c_size_t) * 4, hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))
  call rocsparseCheck(rocsparse_create_spvec_descr(x, n, nnz, d_ind, d_x, rocsparse_indextype_i32, &
       rocsparse_index_base_zero, rocsparse_datatype_f64_r))
  call rocsparseCheck(rocsparse_create_dnvec_descr(y, n, d_y, rocsparse_datatype_f64_r))

  ! gather
  call reset()
  call rocsparseCheck(rocsparse_gather(handle, y, x))
  call fetch()
  ex = (/1.0d0, 3.0d0, 5.0d0/)
  ey = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0/)
  call check("rocsparse_gather")

  ! scatter
  call reset()
  call rocsparseCheck(rocsparse_scatter(handle, x, y))
  call fetch()
  ex = (/1.0d0, 2.0d0, 3.0d0/)
  ey = (/1.0d0, 2.0d0, 2.0d0, 4.0d0, 3.0d0/)
  call check("rocsparse_scatter")

  ! rot
  call reset()
  c = 0.0d0
  s = 1.0d0
  call rocsparseCheck(rocsparse_rot(handle, c_loc(c), c_loc(s), x, y))
  call fetch()
  ex = (/1.0d0, 3.0d0, 5.0d0/)
  ey = (/-1.0d0, 2.0d0, -2.0d0, 4.0d0, -3.0d0/)
  call check("rocsparse_rot")

  ! axpby
  call reset()
  alpha = 2.0d0
  beta = 1.0d0
  call rocsparseCheck(rocsparse_axpby(handle, c_loc(alpha), x, c_loc(beta), y))
  call fetch()
  ex = (/1.0d0, 2.0d0, 3.0d0/)
  ey = (/3.0d0, 2.0d0, 7.0d0, 4.0d0, 11.0d0/)
  call check("rocsparse_axpby")

  ! spvv: a null temp_buffer returns the buffer size, then the dot product.
  call reset()
  buf_size = 0
  res = 0.0d0
  call rocsparseCheck(rocsparse_spvv(handle, rocsparse_operation_none, x, y, c_loc(res), &
       rocsparse_datatype_f64_r, c_loc(buf_size), c_null_ptr))
  call hipCheck(hipMalloc(d_buf, max(buf_size, 1_c_size_t)))
  call rocsparseCheck(rocsparse_spvv(handle, rocsparse_operation_none, x, y, c_loc(res), &
       rocsparse_datatype_f64_r, c_loc(buf_size), d_buf))
  call hipCheck(hipDeviceSynchronize())
  if (abs(res - 22.0d0) > 1.0d-12) then
    write(*,*) "FAILED! rocsparse_spvv returned ", res, " expected 22"
    call exit(1)
  end if

  call rocsparseCheck(rocsparse_destroy_dnvec_descr(y))
  call rocsparseCheck(rocsparse_destroy_spvec_descr(x))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(d_buf))
  call hipCheck(hipFree(d_y))
  call hipCheck(hipFree(d_x))
  call hipCheck(hipFree(d_ind))

  write(*,*) "PASSED!"

contains

  subroutine reset()
    h_x = (/1.0d0, 2.0d0, 3.0d0/)
    h_y = (/1.0d0, 2.0d0, 3.0d0, 4.0d0, 5.0d0/)
    call hipCheck(hipMemcpy(d_x, c_loc(h_x(1)), int(nnz, c_size_t) * 8, hipMemcpyHostToDevice))
    call hipCheck(hipMemcpy(d_y, c_loc(h_y(1)), int(n, c_size_t) * 8, hipMemcpyHostToDevice))
  end subroutine reset

  subroutine fetch()
    call hipCheck(hipDeviceSynchronize())
    call hipCheck(hipMemcpy(c_loc(h_x(1)), d_x, int(nnz, c_size_t) * 8, hipMemcpyDeviceToHost))
    call hipCheck(hipMemcpy(c_loc(h_y(1)), d_y, int(n, c_size_t) * 8, hipMemcpyDeviceToHost))
  end subroutine fetch

  subroutine check(what)
    character(*), intent(in) :: what
    integer :: i

    do i = 1, int(nnz)
      if (abs(h_x(i) - ex(i)) > 1.0d-12) then
        write(*,*) "FAILED! ", what, " x(", i, ") = ", h_x(i), " expected ", ex(i)
        call exit(1)
      end if
    end do
    do i = 1, int(n)
      if (abs(h_y(i) - ey(i)) > 1.0d-12) then
        write(*,*) "FAILED! ", what, " y(", i, ") = ", h_y(i), " expected ", ey(i)
        call exit(1)
      end if
    end do
  end subroutine check

end program rocsparse_generic_level1_test
