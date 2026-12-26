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
! rocSPARSE iterative ILU(0) in every precision (Fortran 2003)
!
! For each precision: rocsparse_csritilu0_buffer_size and
! rocsparse_csritilu0_preprocess on the pattern of a 3x3 tridiagonal matrix,
! then rocsparse_Xcsritilu0_compute and rocsparse_Xcsritilu0_compute_ex
! (nfreeiter = 1) starting each time from ilu0 = 0, with the options
! stopping_criteria + compute_nrm_residual + convergence_history and at most
! 100 iterations. For a tridiagonal matrix ILU(0) has no fill-in, so the
! iteration converges to the exact LU factors (unit lower L and U packed in
! the CSR pattern), which are checked against the host values:
!
!   real:    A = [ 4 1 0 ; 1 4 1 ; 0 1 4 ]
!   complex: A = [ d a 0 ; b d a ; 0 b d ],  d = (4,1), a = (1,-1), b = (2,1)
!
! After each compute rocsparse_Xcsritilu0_history must return a number of
! iterations between 1 and 100 and a last logged residual below 1e-5 (the
! residual history is stored after the correction history, at data(niter+i)).
!!!!!!!!!!!!!!

program rocsparse_csritilu0_variants
  use iso_c_binding
  use hip
  use rocsparse
  implicit none
  integer(c_int), parameter :: m = 3, nnz = 7, maxiter = 100
  integer(c_int), parameter :: alg = rocsparse_itilu0_alg_default
  integer(c_int), parameter :: opts = rocsparse_itilu0_option_stopping_criteria + &
       rocsparse_itilu0_option_compute_nrm_residual + rocsparse_itilu0_option_convergence_history
  integer(c_int), target :: hRowPtr(m+1) = (/0, 2, 5, 7/)
  integer(c_int), target :: hColInd(nnz) = (/0, 1, 0, 1, 2, 1, 2/)
  complex(c_double_complex) :: hIn(nnz), hExp(nnz)
  type(c_ptr) :: handle = c_null_ptr
  type(c_ptr) :: dRowPtr = c_null_ptr, dColInd = c_null_ptr

  write(*,"(a)",advance="no") "-- Running test 'rocsparse_csritilu0_variants' (Fortran 2003 interfaces) - "

  call hipCheck(hipMalloc(dRowPtr, int(m+1,c_size_t) * 4))
  call hipCheck(hipMalloc(dColInd, int(nnz,c_size_t) * 4))
  call hipCheck(hipMemcpy(dRowPtr, c_loc(hRowPtr(1)), int(m+1,c_size_t) * 4, hipMemcpyHostToDevice))
  call hipCheck(hipMemcpy(dColInd, c_loc(hColInd(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
  call rocsparseCheck(rocsparse_create_handle(handle))

  call setup((4.0d0, 0.0d0), (1.0d0, 0.0d0), (1.0d0, 0.0d0))
  call run_s()
  call run_d()
  call setup((4.0d0, 1.0d0), (1.0d0, -1.0d0), (2.0d0, 1.0d0))
  call run_c()
  call run_z()

  call rocsparseCheck(rocsparse_destroy_handle(handle))
  call hipCheck(hipFree(dRowPtr))
  call hipCheck(hipFree(dColInd))
  write(*,*) "PASSED!"

contains

  ! hIn = A in CSR order, hExp = its exact LU factors packed.
  subroutine setup(d, a, b)
    complex(c_double_complex), intent(in) :: d, a, b

    hIn = (/d, a, b, d, a, b, d/)
    hExp(1) = d
    hExp(2) = a
    hExp(3) = b / hExp(1)
    hExp(4) = d - hExp(3)*hExp(2)
    hExp(5) = a
    hExp(6) = b / hExp(4)
    hExp(7) = d - hExp(6)*hExp(5)
  end subroutine setup

  subroutine check_vals(hOut, tol, label)
    complex(c_double_complex), intent(in) :: hOut(nnz)
    real(c_double), intent(in) :: tol
    character(*), intent(in) :: label
    integer :: i

    do i = 1, nnz
       if (abs(hOut(i) - hExp(i)) > tol) then
          write(*,*) "FAILED! ", label, ": ilu0(", i, ") = ", hOut(i), " expected ", hExp(i)
          call exit(1)
       end if
    end do
  end subroutine check_vals

  subroutine check_history(niter, last, label)
    integer(c_int), intent(in) :: niter
    real(c_double), intent(in) :: last
    character(*), intent(in) :: label

    if (niter < 1 .or. niter > maxiter) then
       write(*,*) "FAILED! ", label, ": niter = ", niter
       call exit(1)
    end if
    if (.not. (abs(last) <= 1.0d-5)) then
       write(*,*) "FAILED! ", label, ": last residual = ", last
       call exit(1)
    end if
  end subroutine check_history

  ! Allocate and fill the values, zero the factors, size and preprocess.
  subroutine prepare(bytes, hVal, datatype, dVal, dIlu, dBuf, bufSize)
    integer(c_size_t), intent(in) :: bytes
    type(c_ptr), intent(in) :: hVal
    integer(c_int), intent(in) :: datatype
    type(c_ptr), intent(out) :: dVal, dIlu, dBuf
    integer(c_size_t), target, intent(out) :: bufSize

    call hipCheck(hipMalloc(dVal, int(nnz,c_size_t) * bytes))
    call hipCheck(hipMalloc(dIlu, int(nnz,c_size_t) * bytes))
    call hipCheck(hipMemcpy(dVal, hVal, int(nnz,c_size_t) * bytes, hipMemcpyHostToDevice))
    call rocsparseCheck(rocsparse_csritilu0_buffer_size(handle, alg, opts, maxiter, m, nnz, dRowPtr, dColInd, &
         rocsparse_index_base_zero, datatype, c_loc(bufSize)))
    call hipCheck(hipMalloc(dBuf, max(bufSize, 1_c_size_t)))
    call rocsparseCheck(rocsparse_csritilu0_preprocess(handle, alg, opts, maxiter, m, nnz, dRowPtr, dColInd, &
         rocsparse_index_base_zero, datatype, bufSize, dBuf))
  end subroutine prepare

  subroutine release(dVal, dIlu, dBuf)
    type(c_ptr), intent(in) :: dVal, dIlu, dBuf

    call hipCheck(hipFree(dVal))
    call hipCheck(hipFree(dIlu))
    call hipCheck(hipFree(dBuf))
  end subroutine release

  subroutine run_s()
    character(len=32) :: label
    real(c_float), target :: hVal(nnz), hIlu(nnz), hist(2*maxiter)
    integer(c_int), target :: nmax, niter
    type(c_ptr) :: dVal, dIlu, dBuf
    integer(c_size_t), target :: bufSize
    integer :: k

    hVal = real(hIn, c_float)
    call prepare(4_c_size_t, c_loc(hVal(1)), rocsparse_datatype_f32_r, dVal, dIlu, dBuf, bufSize)
    do k = 1, 2
       hIlu = 0.0
       call hipCheck(hipMemcpy(dIlu, c_loc(hIlu(1)), int(nnz,c_size_t) * 4, hipMemcpyHostToDevice))
       nmax = maxiter
       if (k == 1) then
          label = "scsritilu0_compute"
          call rocsparseCheck(rocsparse_scsritilu0_compute(handle, alg, opts, c_loc(nmax), 1.0e-6_c_float, m, nnz, &
               dRowPtr, dColInd, dVal, dIlu, rocsparse_index_base_zero, bufSize, dBuf))
       else
          label = "scsritilu0_compute_ex"
          call rocsparseCheck(rocsparse_scsritilu0_compute_ex(handle, alg, opts, c_loc(nmax), 1, 1.0e-6_c_float, m, nnz, &
               dRowPtr, dColInd, dVal, dIlu, rocsparse_index_base_zero, bufSize, dBuf))
       end if
       call hipCheck(hipMemcpy(c_loc(hIlu(1)), dIlu, int(nnz,c_size_t) * 4, hipMemcpyDeviceToHost))
       call check_vals(cmplx(hIlu, 0.0, c_double_complex), 1.0d-4, trim(label))
       hist = -1.0
       niter = 0
       call rocsparseCheck(rocsparse_scsritilu0_history(handle, alg, c_loc(niter), c_loc(hist(1)), bufSize, dBuf))
       ! The history is copied to the host with hipMemcpyAsync and no stream synchronization.
       call hipCheck(hipDeviceSynchronize())
       call check_history(niter, real(hist(min(max(2*niter, 1), 2*maxiter)), c_double), "scsritilu0_history")
    end do
    call release(dVal, dIlu, dBuf)
  end subroutine run_s

  subroutine run_d()
    character(len=32) :: label
    real(c_double), target :: hVal(nnz), hIlu(nnz), hist(2*maxiter)
    integer(c_int), target :: nmax, niter
    type(c_ptr) :: dVal, dIlu, dBuf
    integer(c_size_t), target :: bufSize
    integer :: k

    hVal = real(hIn, c_double)
    call prepare(8_c_size_t, c_loc(hVal(1)), rocsparse_datatype_f64_r, dVal, dIlu, dBuf, bufSize)
    do k = 1, 2
       hIlu = 0.0d0
       call hipCheck(hipMemcpy(dIlu, c_loc(hIlu(1)), int(nnz,c_size_t) * 8, hipMemcpyHostToDevice))
       nmax = maxiter
       if (k == 1) then
          label = "dcsritilu0_compute"
          call rocsparseCheck(rocsparse_dcsritilu0_compute(handle, alg, opts, c_loc(nmax), 1.0d-12, m, nnz, &
               dRowPtr, dColInd, dVal, dIlu, rocsparse_index_base_zero, bufSize, dBuf))
       else
          label = "dcsritilu0_compute_ex"
          call rocsparseCheck(rocsparse_dcsritilu0_compute_ex(handle, alg, opts, c_loc(nmax), 1, 1.0d-12, m, nnz, &
               dRowPtr, dColInd, dVal, dIlu, rocsparse_index_base_zero, bufSize, dBuf))
       end if
       call hipCheck(hipMemcpy(c_loc(hIlu(1)), dIlu, int(nnz,c_size_t) * 8, hipMemcpyDeviceToHost))
       call check_vals(cmplx(hIlu, 0.0d0, c_double_complex), 1.0d-10, trim(label))
       hist = -1.0d0
       niter = 0
       call rocsparseCheck(rocsparse_dcsritilu0_history(handle, alg, c_loc(niter), c_loc(hist(1)), bufSize, dBuf))
       ! The history is copied to the host with hipMemcpyAsync and no stream synchronization.
       call hipCheck(hipDeviceSynchronize())
       call check_history(niter, hist(min(max(2*niter, 1), 2*maxiter)), "dcsritilu0_history")
    end do
    call release(dVal, dIlu, dBuf)
  end subroutine run_d

  subroutine run_c()
    character(len=32) :: label
    complex(c_float_complex), target :: hVal(nnz), hIlu(nnz)
    real(c_float), target :: hist(2*maxiter)
    integer(c_int), target :: nmax, niter
    type(c_ptr) :: dVal, dIlu, dBuf
    integer(c_size_t), target :: bufSize
    integer :: k

    hVal = cmplx(hIn, kind=c_float_complex)
    call prepare(8_c_size_t, c_loc(hVal(1)), rocsparse_datatype_f32_c, dVal, dIlu, dBuf, bufSize)
    do k = 1, 2
       hIlu = (0.0, 0.0)
       call hipCheck(hipMemcpy(dIlu, c_loc(hIlu(1)), int(nnz,c_size_t) * 8, hipMemcpyHostToDevice))
       nmax = maxiter
       if (k == 1) then
          label = "ccsritilu0_compute"
          call rocsparseCheck(rocsparse_ccsritilu0_compute(handle, alg, opts, c_loc(nmax), 1.0e-6_c_float, m, nnz, &
               dRowPtr, dColInd, dVal, dIlu, rocsparse_index_base_zero, bufSize, dBuf))
       else
          label = "ccsritilu0_compute_ex"
          call rocsparseCheck(rocsparse_ccsritilu0_compute_ex(handle, alg, opts, c_loc(nmax), 1, 1.0e-6_c_float, m, nnz, &
               dRowPtr, dColInd, dVal, dIlu, rocsparse_index_base_zero, bufSize, dBuf))
       end if
       call hipCheck(hipMemcpy(c_loc(hIlu(1)), dIlu, int(nnz,c_size_t) * 8, hipMemcpyDeviceToHost))
       call check_vals(cmplx(hIlu, kind=c_double_complex), 1.0d-4, trim(label))
       hist = -1.0
       niter = 0
       call rocsparseCheck(rocsparse_ccsritilu0_history(handle, alg, c_loc(niter), c_loc(hist(1)), bufSize, dBuf))
       ! The history is copied to the host with hipMemcpyAsync and no stream synchronization.
       call hipCheck(hipDeviceSynchronize())
       call check_history(niter, real(hist(min(max(2*niter, 1), 2*maxiter)), c_double), "ccsritilu0_history")
    end do
    call release(dVal, dIlu, dBuf)
  end subroutine run_c

  subroutine run_z()
    character(len=32) :: label
    complex(c_double_complex), target :: hVal(nnz), hIlu(nnz)
    real(c_double), target :: hist(2*maxiter)
    integer(c_int), target :: nmax, niter
    type(c_ptr) :: dVal, dIlu, dBuf
    integer(c_size_t), target :: bufSize
    integer :: k

    hVal = hIn
    call prepare(16_c_size_t, c_loc(hVal(1)), rocsparse_datatype_f64_c, dVal, dIlu, dBuf, bufSize)
    do k = 1, 2
       hIlu = (0.0d0, 0.0d0)
       call hipCheck(hipMemcpy(dIlu, c_loc(hIlu(1)), int(nnz,c_size_t) * 16, hipMemcpyHostToDevice))
       nmax = maxiter
       if (k == 1) then
          label = "zcsritilu0_compute"
          call rocsparseCheck(rocsparse_zcsritilu0_compute(handle, alg, opts, c_loc(nmax), 1.0d-12, m, nnz, &
               dRowPtr, dColInd, dVal, dIlu, rocsparse_index_base_zero, bufSize, dBuf))
       else
          label = "zcsritilu0_compute_ex"
          call rocsparseCheck(rocsparse_zcsritilu0_compute_ex(handle, alg, opts, c_loc(nmax), 1, 1.0d-12, m, nnz, &
               dRowPtr, dColInd, dVal, dIlu, rocsparse_index_base_zero, bufSize, dBuf))
       end if
       call hipCheck(hipMemcpy(c_loc(hIlu(1)), dIlu, int(nnz,c_size_t) * 16, hipMemcpyDeviceToHost))
       call check_vals(hIlu, 1.0d-10, trim(label))
       hist = -1.0d0
       niter = 0
       call rocsparseCheck(rocsparse_zcsritilu0_history(handle, alg, c_loc(niter), c_loc(hist(1)), bufSize, dBuf))
       ! The history is copied to the host with hipMemcpyAsync and no stream synchronization.
       call hipCheck(hipDeviceSynchronize())
       call check_history(niter, hist(min(max(2*niter, 1), 2*maxiter)), "zcsritilu0_history")
    end do
    call release(dVal, dIlu, dBuf)
  end subroutine run_z

end program rocsparse_csritilu0_variants
