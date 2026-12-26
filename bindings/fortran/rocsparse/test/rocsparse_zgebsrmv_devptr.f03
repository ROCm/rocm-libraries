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
! rocsparse zgebsrmv example (general block-sparse matrix-vector multiply, double complex, Fortran 2003)
! see: https://rocm.docs.amd.com/projects/rocSPARSE/en/latest/
!
! Computes y = alpha * A * x + beta * y for a general BSR matrix A with
! rectangular 2x3 blocks (row_block_dim=2 /= col_block_dim=3), so swapping the
! two block dimensions cannot go unnoticed. mb=2 block rows, nb=2 block columns,
! nnzb=3 blocks with the block pattern (a 4x6 dense equivalent)
!   A = [ B1  B2 ]
!       [ 0   B3 ]
! Blocks are stored row-major (rocsparse_direction_row); hVal(i) = i + (mod(i,3)-1)*I, x(i) = i + (2-i)*I.
! The result is checked against the dense reference y = A_dense * x.
!
! f2003 style: device buffers are type(c_ptr) allocated by byte count; host data
! is moved with hipMemcpy + c_loc. alpha/beta are staged in device memory (device pointer mode).
!!!!!!!!!!!!!!
!
program zgebsrmv_devptr
  use iso_c_binding
  use hip
  use rocsparse
  implicit none
  integer :: i, ib, k, r, jc
  integer(c_int), parameter :: mb = 2, nb = 2, nnzb = 3, rbd = 2, cbd = 3
  integer(c_int), parameter :: mdim = mb * rbd, ndim = nb * cbd   ! 4 x 6
  integer(c_int), parameter :: nval = nnzb * rbd * cbd           ! 18
  integer(c_int), target :: hRowPtr(mb+1) = (/0, 2, 3/)
  integer(c_int), target :: hColInd(nnzb) = (/0, 1, 1/)
  complex(c_double_complex), target :: hVal(nval), hX(ndim), hY(mdim)
  complex(c_double_complex) :: hRef(mdim), hA(mdim, ndim)
  complex(c_double_complex), target :: alpha = (1.0_c_double, 0.0_c_double), beta = (0.0_c_double, 0.0_c_double)

  ! Device-resident copies of the dual-mode scalars; the library reads them
  ! from device memory because the handle is in device pointer mode.
  type(c_ptr) :: d_alpha = c_null_ptr
  type(c_ptr) :: d_beta = c_null_ptr
  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: descr = c_null_ptr
  type(c_ptr) :: dVal, dRowPtr, dColInd, dX, dY
  write(*,"(a)",advance="no") "-- Running test 'rocsparse_zgebsrmv_devptr' (Fortran 2003 interfaces) - "

  do i = 1, nval
     hVal(i) = cmplx(i, mod(i,3) - 1, c_double)
  end do
  do i = 1, ndim
     hX(i) = cmplx(i, 2 - i, c_double)
  end do
  hY = (0.0_c_double, 0.0_c_double)

  ! Dense reference: expand the rbd x cbd blocks (row-major inside a block), then y = A * x.
  hA = (0.0_c_double, 0.0_c_double)
  do ib = 1, mb
     do k = hRowPtr(ib) + 1, hRowPtr(ib+1)
        do r = 1, rbd
           do jc = 1, cbd
              hA((ib-1)*rbd + r, hColInd(k)*cbd + jc) = hVal((k-1)*rbd*cbd + (r-1)*cbd + jc)
           end do
        end do
     end do
  end do
  hRef = alpha * matmul(hA, hX) + beta * hY

  call hipCheck(hipMalloc(dVal,    int(nval,c_size_t) * 16))
  call hipCheck(hipMalloc(dRowPtr, int(mb+1,c_size_t) * 4))
  call hipCheck(hipMalloc(dColInd, int(nnzb,c_size_t) * 4))
  call hipCheck(hipMalloc(dX,      int(ndim,c_size_t) * 16))
  call hipCheck(hipMalloc(dY,      int(mdim,c_size_t) * 16))
  call hipCheck(hipMemcpy(dVal,    c_loc(hVal(1)),    int(nval,c_size_t) * 16, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(mb+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnzb,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dX,      c_loc(hX(1)),      int(ndim,c_size_t) * 16, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dY,      c_loc(hY(1)),      int(mdim,c_size_t) * 16, hipMemcpyHostToDevice))

  call rocsparseCheck(rocsparse_create_handle(handle))

  ! Switch to device pointer mode and stage the scalars in device memory
  call rocsparseCheck(rocsparse_set_pointer_mode(handle, rocsparse_pointer_mode_device))
  call hipCheck(hipMalloc(d_alpha, c_sizeof(alpha)))
  call hipCheck(hipMalloc(d_beta, c_sizeof(beta)))
  call hipCheck(hipMemcpy(d_alpha, c_loc(alpha), c_sizeof(alpha), hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(d_beta, c_loc(beta), c_sizeof(beta), hipMemcpyHostToDevice))
  call rocsparseCheck(rocsparse_create_mat_descr(descr))
  call rocsparseCheck(rocsparse_zgebsrmv(handle, rocsparse_direction_row, rocsparse_operation_none, &
       mb, nb, nnzb, d_alpha, descr, dVal, dRowPtr, dColInd, rbd, cbd, dX, d_beta, dY))
  call hipCheck(hipDeviceSynchronize())
  call hipCheck(hipMemcpy(c_loc(hY(1)), dY, int(mdim,c_size_t) * 16, hipMemcpyDeviceToHost))

  do i = 1, mdim
     if (abs(hY(i) - hRef(i)) > 1.0d-12 * max(abs(hRef(i)), 1.0d0)) then
        write(*,*) "FAILED! y(", i, ") = ", hY(i), " expected ", hRef(i); call exit(1)
     end if
  end do
  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dVal)); call hipCheck(hipFree(dRowPtr)); call hipCheck(hipFree(dColInd))
  call hipCheck(hipFree(dX)); call hipCheck(hipFree(dY))
  call hipCheck(hipFree(d_alpha))
  call hipCheck(hipFree(d_beta))
  write(*,*) "PASSED!"
end program zgebsrmv_devptr
