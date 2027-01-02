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
! hipSPARSE SpGEMM and SpGEAM descriptors: create and destroy
! (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! Creates a SpGEMM descriptor and a SpGEAM descriptor, checks that both calls
! succeed and return non null descriptors, and destroys them in the reverse
! order.
!!!!!!!!!!!!!!
!
program hipsparse_spgemm_spgeam_descr
  use iso_c_binding
  use hip
  use hipsparse

  implicit none

  type(c_ptr) :: spgemm = c_null_ptr, spgeam = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_spgemm_spgeam_descr' (Fortran 2003 interfaces) - "

  call hipsparseCheck(hipsparseSpGEMM_createDescr(spgemm))
  if (.not. c_associated(spgemm)) then
     write(*,*) "FAILED! hipsparseSpGEMM_createDescr returned a null descriptor"
     stop 1
  end if
  call hipsparseCheck(hipsparseSpGEAM_createDescr(spgeam))
  if (.not. c_associated(spgeam)) then
     write(*,*) "FAILED! hipsparseSpGEAM_createDescr returned a null descriptor"
     stop 1
  end if

  call hipsparseCheck(hipsparseSpGEAM_destroyDescr(spgeam))
  call hipsparseCheck(hipsparseSpGEMM_destroyDescr(spgemm))

  write(*,*) "PASSED!"

end program hipsparse_spgemm_spgeam_descr
