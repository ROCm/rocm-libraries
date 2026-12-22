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
! rocSPARSE auxiliary routines (Fortran 2003)
!
! - The matrix descriptor setters (index base, matrix type, fill mode, diagonal
!   type, storage mode) with values other than the defaults, read back with the
!   getters, then rocsparse_copy_mat_descr into a second descriptor whose
!   getters must return the same values.
! - rocsparse_copy_mat_info and rocsparse_copy_color_info between two freshly
!   created objects.
! - rocsparse_get_status_description gives non-empty, different strings for
!   success and invalid_pointer; rocsparse_error_get_message of a null error
!   descriptor returns a null pointer.
! - rocsparse_state_roctx is 1 after rocsparse_enable_roctx and 0 after
!   rocsparse_disable_roctx.
! - rocsparse_set_identity_permutation writes 0..3 and
!   rocsparse_inverse_permutation inverts p = (2,0,3,1) into q = (1,3,0,2).
!!!!!!!!!!!!!!

program rocsparse_aux_test

  use iso_c_binding
  use hip
  use rocsparse

  implicit none

  integer(c_int), parameter :: n = 4
  integer(c_int), target :: h_p(4), h_q(4)
  integer(c_int) :: e_q(4) = (/1, 3, 0, 2/)
  type(c_ptr) :: handle = c_null_ptr, descr = c_null_ptr, descr2 = c_null_ptr
  type(c_ptr) :: info = c_null_ptr, info2 = c_null_ptr, color = c_null_ptr, color2 = c_null_ptr
  type(c_ptr) :: d_p = c_null_ptr, d_q = c_null_ptr
  integer :: i

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_aux_test' (Fortran 2003 interfaces) - "

  call rocsparseCheck(rocsparse_create_handle(handle))

  ! Matrix descriptor setters and getters.
  call rocsparseCheck(rocsparse_create_mat_descr(descr))
  call rocsparseCheck(rocsparse_set_mat_index_base(descr, rocsparse_index_base_one))
  call rocsparseCheck(rocsparse_set_mat_type(descr, rocsparse_matrix_type_triangular))
  call rocsparseCheck(rocsparse_set_mat_fill_mode(descr, rocsparse_fill_mode_upper))
  call rocsparseCheck(rocsparse_set_mat_diag_type(descr, rocsparse_diag_type_unit))
  call rocsparseCheck(rocsparse_set_mat_storage_mode(descr, rocsparse_storage_mode_unsorted))
  call check_descr(descr, "set")

  ! Copy into a second descriptor.
  call rocsparseCheck(rocsparse_create_mat_descr(descr2))
  call rocsparseCheck(rocsparse_copy_mat_descr(descr2, descr))
  call check_descr(descr2, "rocsparse_copy_mat_descr")

  ! Mat info and color info copies.
  call rocsparseCheck(rocsparse_create_mat_info(info))
  call rocsparseCheck(rocsparse_create_mat_info(info2))
  call rocsparseCheck(rocsparse_copy_mat_info(info2, info))
  call rocsparseCheck(rocsparse_create_color_info(color))
  call rocsparseCheck(rocsparse_create_color_info(color2))
  call rocsparseCheck(rocsparse_copy_color_info(color2, color))

  ! Status descriptions and error messages.
  if (len(c_string(rocsparse_get_status_description(rocsparse_status_success))) == 0 .or. &
      len(c_string(rocsparse_get_status_description(rocsparse_status_invalid_pointer))) == 0) then
    write(*,*) "FAILED! rocsparse_get_status_description returned a null or empty string"
    call exit(1)
  end if
  if (c_string(rocsparse_get_status_description(rocsparse_status_success)) == &
      c_string(rocsparse_get_status_description(rocsparse_status_invalid_pointer))) then
    write(*,*) "FAILED! rocsparse_get_status_description gives two statuses the same description"
    call exit(1)
  end if
  if (c_associated(rocsparse_error_get_message(c_null_ptr))) then
    write(*,*) "FAILED! rocsparse_error_get_message of a null error is not null"
    call exit(1)
  end if

  ! rocTX switch.
  call rocsparse_enable_roctx()
  if (rocsparse_state_roctx() /= 1) then
    write(*,*) "FAILED! rocsparse_state_roctx is not 1 after rocsparse_enable_roctx"
    call exit(1)
  end if
  call rocsparse_disable_roctx()
  if (rocsparse_state_roctx() /= 0) then
    write(*,*) "FAILED! rocsparse_state_roctx is not 0 after rocsparse_disable_roctx"
    call exit(1)
  end if

  ! Identity permutation, then the inverse of p = (2,0,3,1).
  call hipCheck(hipMalloc(d_p, int(n, c_size_t) * 4))
  call hipCheck(hipMalloc(d_q, int(n, c_size_t) * 4))
  call rocsparseCheck(rocsparse_set_identity_permutation(handle, int(n, c_int64_t), d_p, rocsparse_indextype_i32))
  call hipCheck(hipDeviceSynchronize())
  h_p = -1
  call hipCheck(hipMemcpy(c_loc(h_p(1)), d_p, int(n, c_size_t) * 4, hipMemcpyDeviceToHost))
  do i = 1, n
    if (h_p(i) /= i - 1) then
      write(*,*) "FAILED! rocsparse_set_identity_permutation p(", i, ") = ", h_p(i)
      call exit(1)
    end if
  end do
  h_p = (/2, 0, 3, 1/)
  call hipCheck(hipMemcpy(d_p, c_loc(h_p(1)), int(n, c_size_t) * 4, hipMemcpyHostToDevice))
  call rocsparseCheck(rocsparse_inverse_permutation(handle, n, d_p, d_q, rocsparse_index_base_zero))
  call hipCheck(hipDeviceSynchronize())
  h_q = -1
  call hipCheck(hipMemcpy(c_loc(h_q(1)), d_q, int(n, c_size_t) * 4, hipMemcpyDeviceToHost))
  do i = 1, n
    if (h_q(i) /= e_q(i)) then
      write(*,*) "FAILED! rocsparse_inverse_permutation q(", i, ") = ", h_q(i), " expected ", e_q(i)
      call exit(1)
    end if
  end do

  call hipCheck(hipFree(d_q))
  call hipCheck(hipFree(d_p))
  call rocsparseCheck(rocsparse_destroy_color_info(color2))
  call rocsparseCheck(rocsparse_destroy_color_info(color))
  call rocsparseCheck(rocsparse_destroy_mat_info(info2))
  call rocsparseCheck(rocsparse_destroy_mat_info(info))
  call rocsparseCheck(rocsparse_destroy_mat_descr(descr2))
  call rocsparseCheck(rocsparse_destroy_mat_descr(descr))
  call rocsparseCheck(rocsparse_destroy_handle(handle))

  write(*,*) "PASSED!"

contains

  subroutine check_descr(d, what)
    type(c_ptr), intent(in) :: d
    character(*), intent(in) :: what

    if (rocsparse_get_mat_index_base(d) /= rocsparse_index_base_one .or. &
        rocsparse_get_mat_type(d) /= rocsparse_matrix_type_triangular .or. &
        rocsparse_get_mat_fill_mode(d) /= rocsparse_fill_mode_upper .or. &
        rocsparse_get_mat_diag_type(d) /= rocsparse_diag_type_unit .or. &
        rocsparse_get_mat_storage_mode(d) /= rocsparse_storage_mode_unsorted) then
      write(*,*) "FAILED! ", what, ": the descriptor getters do not return the values set"
      call exit(1)
    end if
  end subroutine check_descr

  ! The NUL-terminated C string at p as a Fortran string, empty if p is null.
  function c_string(p) result(s)
    type(c_ptr), intent(in) :: p
    character(:), allocatable :: s
    character(kind=c_char), pointer :: chars(:)
    integer :: k

    if (.not. c_associated(p)) then
      s = ""
      return
    end if
    call c_f_pointer(p, chars, [1024])
    k = 0
    do while (k < 1024)
      if (chars(k + 1) == c_null_char) exit
      k = k + 1
    end do
    allocate(character(k) :: s)
    s = transfer(chars(1:k), s)
  end function c_string

end program rocsparse_aux_test
