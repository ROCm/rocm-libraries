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
! hipsparseSetStream / hipsparseGetStream and hipsparseCreateIdentityPermutation
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! A stream created with hipStreamCreate is set on the handle and read back with
! hipsparseGetStream, which must return the same stream. The identity
! permutation of size n is then built on that stream into a device array and
! copied back, it must be 0, 1, ..., n-1.
!!!!!!!!!!!!!!
!
program hipsparse_stream
  use iso_c_binding
  use hip
  use hipsparse

  implicit none

  integer(c_int), parameter :: n = 6
  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: stream = c_null_ptr
  type(c_ptr) :: stream_out = c_null_ptr
  type(c_ptr) :: d_p = c_null_ptr
  integer(c_int), target :: h_p(n)
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_stream' (Fortran 2003 interfaces) - "

  call hipsparseCheck(hipsparseCreate(handle))
  call hipCheck(hipStreamCreate(stream))

  call hipsparseCheck(hipsparseSetStream(handle, stream))
  call hipsparseCheck(hipsparseGetStream(handle, stream_out))
  if (.not. c_associated(stream_out, stream)) then
     write(*,*) "FAILED! hipsparseGetStream did not return the stream set with hipsparseSetStream"
     stop 1
  end if

  call hipCheck(hipMalloc(d_p, int(n,c_size_t) * 4))
  call hipsparseCheck(hipsparseCreateIdentityPermutation(handle, n, d_p))
  call hipCheck(hipStreamSynchronize(stream))
  h_p = -1
  call hipCheck(hipMemcpy(c_loc(h_p(1)), d_p, int(n,c_size_t) * 4, hipMemcpyDeviceToHost))
  do i = 1, n
     if (h_p(i) /= i - 1) then
        write(*,*) "FAILED! hipsparseCreateIdentityPermutation gave p = ", h_p
        stop 1
     end if
  end do

  call hipCheck(hipFree(d_p))
  call hipsparseCheck(hipsparseDestroy(handle))
  call hipCheck(hipStreamDestroy(stream))

  write(*,*) "PASSED!"

end program hipsparse_stream
