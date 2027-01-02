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
! rocSPARSE debug and logging toggles (Fortran 2003)
!
! Turns each debug mode on and off again and checks the matching
! rocsparse_state_debug_* query reports 1 after enable and 0 after disable.
! Debug warnings have no query, so they are only toggled. No rocSPARSE work is
! done while a mode is on, and the test ends by checking that every mode is
! off again.
!!!!!!!!!!!!!!

program rocsparse_debug_toggles

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_debug_toggles' (Fortran 2003 interfaces) - "

  call rocsparse_enable_debug_kernel_launch()
  call check_state(rocsparse_state_debug_kernel_launch(), 1, "rocsparse_enable_debug_kernel_launch")
  call rocsparse_disable_debug_kernel_launch()
  call check_state(rocsparse_state_debug_kernel_launch(), 0, "rocsparse_disable_debug_kernel_launch")

  call rocsparse_enable_debug_arguments()
  call check_state(rocsparse_state_debug_arguments(), 1, "rocsparse_enable_debug_arguments")
  call rocsparse_disable_debug_arguments()
  call check_state(rocsparse_state_debug_arguments(), 0, "rocsparse_disable_debug_arguments")

  call rocsparse_enable_debug_arguments_verbose()
  call check_state(rocsparse_state_debug_arguments_verbose(), 1, "rocsparse_enable_debug_arguments_verbose")
  call rocsparse_disable_debug_arguments_verbose()
  call check_state(rocsparse_state_debug_arguments_verbose(), 0, "rocsparse_disable_debug_arguments_verbose")

  call rocsparse_enable_debug_force_host_assert()
  call check_state(rocsparse_state_debug_force_host_assert(), 1, "rocsparse_enable_debug_force_host_assert")
  call rocsparse_disable_debug_force_host_assert()
  call check_state(rocsparse_state_debug_force_host_assert(), 0, "rocsparse_disable_debug_force_host_assert")

  call rocsparse_enable_debug_warnings()
  call rocsparse_disable_debug_warnings()

  call rocsparse_enable_debug_verbose()
  call check_state(rocsparse_state_debug_verbose(), 1, "rocsparse_enable_debug_verbose")
  call rocsparse_disable_debug_verbose()
  call check_state(rocsparse_state_debug_verbose(), 0, "rocsparse_disable_debug_verbose")

  ! rocsparse_enable_debug also turns on debug verbose and debug arguments,
  ! rocsparse_disable_debug turns them off.
  call rocsparse_enable_debug()
  call check_state(rocsparse_state_debug(), 1, "rocsparse_enable_debug")
  call rocsparse_disable_debug()
  call check_state(rocsparse_state_debug(), 0, "rocsparse_disable_debug")

  ! Everything is off again.
  call check_state(rocsparse_state_debug_kernel_launch(), 0, "final rocsparse_state_debug_kernel_launch")
  call check_state(rocsparse_state_debug_arguments(), 0, "final rocsparse_state_debug_arguments")
  call check_state(rocsparse_state_debug_arguments_verbose(), 0, "final rocsparse_state_debug_arguments_verbose")
  call check_state(rocsparse_state_debug_force_host_assert(), 0, "final rocsparse_state_debug_force_host_assert")
  call check_state(rocsparse_state_debug_verbose(), 0, "final rocsparse_state_debug_verbose")
  call check_state(rocsparse_state_debug(), 0, "final rocsparse_state_debug")

  write(*,*) "PASSED!"

contains

  subroutine check_state(state, expected, what)
    integer(c_int), intent(in) :: state
    integer, intent(in) :: expected
    character(*), intent(in) :: what

    if (state /= expected) then
      write(*,*) "FAILED! after ", what, " the state is ", state, " expected ", expected
      call exit(1)
    end if
  end subroutine check_state

end program rocsparse_debug_toggles
