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
! hipsparseGetErrorName / hipsparseGetErrorString (Fortran 2003 interfaces)
! see: https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/
!
! Both routines return a C string owned by the library. The test calls each one
! with HIPSPARSE_STATUS_SUCCESS and with HIPSPARSE_STATUS_INVALID_VALUE and
! checks that the returned pointer is not null and the string is not empty.
! The two names must also differ.
!!!!!!!!!!!!!!
!
program hipsparse_error_strings
  use iso_c_binding
  use hip
  use hipsparse

  implicit none

  character(len=256) :: name_ok, name_err, str_ok, str_err

  write(*,"(a)",advance="no") "-- Running test 'hipsparse_error_strings' (Fortran 2003 interfaces) - "

  call check_string(hipsparseGetErrorName(HIPSPARSE_STATUS_SUCCESS), "hipsparseGetErrorName(SUCCESS)", name_ok)
  call check_string(hipsparseGetErrorName(HIPSPARSE_STATUS_INVALID_VALUE), &
                    "hipsparseGetErrorName(INVALID_VALUE)", name_err)
  call check_string(hipsparseGetErrorString(HIPSPARSE_STATUS_SUCCESS), "hipsparseGetErrorString(SUCCESS)", str_ok)
  call check_string(hipsparseGetErrorString(HIPSPARSE_STATUS_INVALID_VALUE), &
                    "hipsparseGetErrorString(INVALID_VALUE)", str_err)

  if (trim(name_ok) == trim(name_err)) then
     write(*,*) "FAILED! hipsparseGetErrorName gives the same name for SUCCESS and INVALID_VALUE: ", trim(name_ok)
     stop 1
  end if

  write(*,*) "PASSED!"

contains

  ! Check that a C string returned by the library is not null and not empty,
  ! and copy it into a Fortran string.
  subroutine check_string(cptr, what, res)
    type(c_ptr), intent(in) :: cptr
    character(len=*), intent(in) :: what
    character(len=256), intent(out) :: res
    character(kind=c_char), pointer :: chars(:)
    integer :: i

    res = " "
    if (.not. c_associated(cptr)) then
       write(*,*) "FAILED! ", what, " returned a null pointer"
       stop 1
    end if
    call c_f_pointer(cptr, chars, [len(res)])
    do i = 1, len(res)
       if (chars(i) == c_null_char) exit
       res(i:i) = chars(i)
    end do
    if (len_trim(res) == 0) then
       write(*,*) "FAILED! ", what, " returned an empty string"
       stop 1
    end if
  end subroutine check_string

end program hipsparse_error_strings
