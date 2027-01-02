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
! rocSPARSE status names and handle stream (Fortran 2003)
!
! rocsparse_get_status_name must return non-empty and different C strings for
! rocsparse_status_success and rocsparse_status_invalid_pointer. Then a HIP
! stream set on a handle with rocsparse_set_stream must come back unchanged
! from rocsparse_get_stream.
!!!!!!!!!!!!!!

program rocsparse_status_stream

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: stream = c_null_ptr
  type(c_ptr) :: got = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_status_stream' (Fortran 2003 interfaces) - "

  if (len(status_name(rocsparse_status_success)) == 0 .or. &
      len(status_name(rocsparse_status_invalid_pointer)) == 0) then
    write(*,*) "FAILED! rocsparse_get_status_name returned a null or empty string"
    call exit(1)
  end if
  if (status_name(rocsparse_status_success) == status_name(rocsparse_status_invalid_pointer)) then
    write(*,*) "FAILED! rocsparse_get_status_name gives success and invalid_pointer the same name"
    call exit(1)
  end if

  call hipCheck(hipStreamCreate(stream))
  call rocsparseCheck(rocsparse_create_handle(handle))

  call rocsparseCheck(rocsparse_set_stream(handle, stream))
  call rocsparseCheck(rocsparse_get_stream(handle, got))
  if (.not. c_associated(got, stream)) then
    write(*,*) "FAILED! rocsparse_get_stream did not return the stream given to rocsparse_set_stream"
    call exit(1)
  end if

  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipStreamDestroy(stream))

  write(*,*) "PASSED!"

contains

  ! The NUL-terminated string rocsparse_get_status_name returns, as a Fortran
  ! string, empty if the pointer is null.
  function status_name(code) result(s)
    integer(kind(rocsparse_status_success)), intent(in) :: code
    character(:), allocatable :: s
    character(kind=c_char), pointer :: chars(:)
    type(c_ptr) :: p
    integer :: n

    p = rocsparse_get_status_name(code)
    if (.not. c_associated(p)) then
      s = ""
      return
    end if
    call c_f_pointer(p, chars, [256])
    n = 0
    do while (n < 256)
      if (chars(n + 1) == c_null_char) exit
      n = n + 1
    end do
    allocate(character(n) :: s)
    s = transfer(chars(1:n), s)
  end function status_name

end program rocsparse_status_stream
