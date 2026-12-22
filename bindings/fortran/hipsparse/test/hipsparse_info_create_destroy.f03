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
! hipSPARSE info structures: create and destroy (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! Creates and destroys the bsrsv2, bsrsm2, bsrilu02, bsric02, csric02,
! csru2csr and prune info structures. Every call must succeed and every
! created info must not be a null pointer. They are destroyed in the reverse
! order of creation.
!!!!!!!!!!!!!!
!
program hipsparse_info_create_destroy
  use iso_c_binding
  use hip
  use hipsparse

  implicit none

  type(c_ptr) :: bsrsv2 = c_null_ptr, bsrsm2 = c_null_ptr, bsrilu02 = c_null_ptr
  type(c_ptr) :: bsric02 = c_null_ptr, csric02 = c_null_ptr, csru2csr = c_null_ptr
  type(c_ptr) :: prune = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_info_create_destroy' (Fortran 2003 interfaces) - "

  call hipsparseCheck(hipsparseCreateBsrsv2Info(bsrsv2))
  call check_created(bsrsv2, "hipsparseCreateBsrsv2Info")
  call hipsparseCheck(hipsparseCreateBsrsm2Info(bsrsm2))
  call check_created(bsrsm2, "hipsparseCreateBsrsm2Info")
  call hipsparseCheck(hipsparseCreateBsrilu02Info(bsrilu02))
  call check_created(bsrilu02, "hipsparseCreateBsrilu02Info")
  call hipsparseCheck(hipsparseCreateBsric02Info(bsric02))
  call check_created(bsric02, "hipsparseCreateBsric02Info")
  call hipsparseCheck(hipsparseCreateCsric02Info(csric02))
  call check_created(csric02, "hipsparseCreateCsric02Info")
  call hipsparseCheck(hipsparseCreateCsru2csrInfo(csru2csr))
  call check_created(csru2csr, "hipsparseCreateCsru2csrInfo")
  call hipsparseCheck(hipsparseCreatePruneInfo(prune))
  call check_created(prune, "hipsparseCreatePruneInfo")

  call hipsparseCheck(hipsparseDestroyPruneInfo(prune))
  call hipsparseCheck(hipsparseDestroyCsru2csrInfo(csru2csr))
  call hipsparseCheck(hipsparseDestroyCsric02Info(csric02))
  call hipsparseCheck(hipsparseDestroyBsric02Info(bsric02))
  call hipsparseCheck(hipsparseDestroyBsrilu02Info(bsrilu02))
  call hipsparseCheck(hipsparseDestroyBsrsm2Info(bsrsm2))
  call hipsparseCheck(hipsparseDestroyBsrsv2Info(bsrsv2))

  write(*,*) "PASSED!"

contains

  subroutine check_created(obj, what)
    type(c_ptr), intent(in) :: obj
    character(len=*), intent(in) :: what

    if (.not. c_associated(obj)) then
       write(*,*) "FAILED! ", what, " returned a null pointer"
       stop 1
    end if
  end subroutine check_created

end program hipsparse_info_create_destroy
