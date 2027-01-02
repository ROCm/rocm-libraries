/************************************************************************
 * Derived from the BSD3-licensed
 * LAPACK routine (version 3.8.0) --
 *     Univ. of Tennessee, Univ. of California Berkeley,
 *     Univ. of Colorado Denver and NAG Ltd..
 *     November 2017
 * Copyright (C) 2019-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 * *************************************************************************/

#pragma once

#include "rocblas.hpp"
#include "rocsolver/rocsolver.h"
#include "rocsolver_run_specialized_kernels.hpp"

ROCSOLVER_BEGIN_NAMESPACE

// Used in larfg to set tau and beta to generate a Householder reflector.
//
// On entry:
//      alpha is x[0]
//      norms is norm( x[1:n-1] )^2
//      A positive scale denotes a nontrivial reflector evaluated in scaled
//      units. The caller has checked the original tail and imaginary part,
//      since their squares can round to zero even after scaling.
// On exit:
//      tau   is Householder scalar, tau = (beta - x[0]) / beta.
//            In real case, this is 2 / (v^T v).
//      norms is scaling factor, 1 / (alpha - norm( x )), to normalize v[0] = 1.
//      if beta is null:
//          Like LAPACK, store beta in place over alpha.
//          alpha is [+-] norm( x ), sign chosen to avoid cancellation.
//      else:
//          Store explicit 1 in alpha (which is x[0]), and store beta separately.
//          alpha is 1.
//          beta  is [+-] norm( x ).
//
// If norms == 0 and imag(alpha) == 0 on input, LAPACK sets tau = 0, so
// Householder reflector H = I and triangular factor T is singular,
// which causes issues in larft_inverse. Instead, we set tau = 2,
// so H = [ -1  0 ], and T is non-singular.
//        [  0  I ]
//
template <typename T, typename S, std::enable_if_t<!rocblas_is_complex<T>, int> = 0>
__device__ void run_set_taubeta(T* tau, T* norms, T* alpha, S* beta, S scale = 0)
{
    const auto ignore_beta = (beta == nullptr);
    if(scale || norms[0] > 0)
    {
        const T ar = scale ? alpha[0] * scale : alpha[0];
        T norm = sqrt(norms[0] + ar * ar);
        norm = alpha[0] >= 0 ? -norm : norm;

        // scaling factor:
        norms[0] = 1.0 / (ar - norm);

        // tau:
        tau[0] = (norm - ar) / norm;

        // beta:
        if(scale)
            norm /= scale;
        if(ignore_beta)
        {
            alpha[0] = norm;
        }
        else
        {
            beta[0] = norm;
            alpha[0] = 1;
        }
    }
    else
    {
#ifdef ROCSOLVER_ENABLE_LARFG_TAU2
        // Set tau = 2. Differs from LAPACK, which sets tau = 0, H = I.
        norms[0] = 1;
        tau[0] = 2;

        // beta:
        if(ignore_beta)
        {
            alpha[0] = -alpha[0];
        }
        else
        {
            beta[0] = -alpha[0];
            alpha[0] = 1;
        }
#else
        norms[0] = 1;
        tau[0] = 0;

        // beta:
        if(!ignore_beta)
        {
            beta[0] = alpha[0];
            alpha[0] = 1;
        }
#endif
    }
}

template <typename T, typename S, std::enable_if_t<rocblas_is_complex<T>, int> = 0>
__device__ void run_set_taubeta(T* tau, T* norms, T* alpha, S* beta, S scale = 0)
{
    S r, rr, ri, ar, ai, ai2;

    ar = alpha[0].real();
    ai = alpha[0].imag();
    if(scale)
    {
        ar *= scale;
        ai *= scale;
    }
    ai2 = ai * ai;

    const auto ignore_beta = (beta == nullptr);
    if(scale || norms[0].real() > 0 || ai2 > 0)
    {
        S norm = sqrt(norms[0].real() + ai2 + ar * ar);
        norm = alpha[0].real() >= 0 ? -norm : norm;

        // scaling factor:
        //    norms[0] = 1.0 / (alpha[0] - norm);
        r = (ar - norm) * (ar - norm) + ai2;
        rr = (ar - norm) / r;
        ri = -ai / r;
        norms[0] = rocblas_complex_num<S>(rr, ri);

        // tau:
        //    tau[0] = (norm - alpha[0]) / norm;
        rr = (norm - ar) / norm;
        ri = -ai / norm;
        tau[0] = rocblas_complex_num<S>(rr, ri);

        // beta:
        if(scale)
            norm /= scale;
        if(ignore_beta)
        {
            alpha[0] = norm;
        }
        else
        {
            beta[0] = norm;
            alpha[0] = 1;
        }
    }
    else
    {
#ifdef ROCSOLVER_ENABLE_LARFG_TAU2
        // Set tau = 2. Differs from LAPACK, which sets tau = 0, H = I.
        norms[0] = 1;
        tau[0] = 2;

        // beta:
        if(ignore_beta)
        {
            alpha[0] = -alpha[0];
        }
        else
        {
            beta[0] = -alpha[0].real();
            alpha[0] = 1;
        }
#else
        norms[0] = 1;
        tau[0] = 0;

        // beta:
        if(!ignore_beta)
        {
            beta[0] = alpha[0].real();
            alpha[0] = 1;
        }
#endif
    }
}

template <typename T, typename I, typename S, typename U>
ROCSOLVER_KERNEL void set_taubeta(T* tauA,
                                  const rocblas_stride strideP,
                                  T* norms,
                                  U alphaA,
                                  const rocblas_stride shiftA,
                                  const rocblas_stride strideA,
                                  S* betaA,
                                  const rocblas_stride shiftb,
                                  const rocblas_stride strideb)
{
    I bid = hipBlockIdx_x;

    // select batch instance
    T* alpha = load_ptr_batch<T>(alphaA, bid, shiftA, strideA);
    S* beta = betaA ? load_ptr_batch<S>(betaA, bid, shiftb, strideb) : nullptr;
    T* tau = tauA + bid * strideP;

    run_set_taubeta<T, S>(tau, norms + bid, alpha, beta);
}

/******************* Host functions ********************************************/
/*******************************************************************************/

template <typename T, typename I>
bool larfg_use_kernel(const hipDeviceProp_t& props, const I n)
{
/*! \brief Overrides the size at which rocSOLVER switches from
    the kernel to the BLAS implementation when executing LARFG.
    Define LARFG_SSKER_MAX_N to set a constant switch value. */
#ifndef LARFG_SSKER_MAX_N
    //
    // Use measured bounds for tested devices, otherwise use default bounds.
    //
    std::string deviceArch(props.gcnArchName);

    if(deviceArch.find("gfx90a") != std::string::npos)
    {
        if constexpr(std::is_same_v<float, T>)
        {
            return n <= 27136;
        }
        else if constexpr(std::is_same_v<double, T>)
        {
            return n <= 20992;
        }
        else if constexpr(std::is_same_v<rocblas_float_complex, T>)
        {
            return n <= 18944;
        }
        else if constexpr(std::is_same_v<rocblas_double_complex, T>)
        {
            return n <= 20992;
        }
    }
    else if(deviceArch.find("gfx942") != std::string::npos)
    {
        if constexpr(std::is_same_v<float, T>)
        {
            return n <= 98304;
        }
        else if constexpr(std::is_same_v<double, T>)
        {
            return n <= 57344;
        }
        else if constexpr(std::is_same_v<rocblas_float_complex, T>)
        {
            return n <= 81920;
        }
        else if constexpr(std::is_same_v<rocblas_double_complex, T>)
        {
            return n <= 57344;
        }
    }
    else if(deviceArch.find("gfx950") != std::string::npos)
    {
        if constexpr(std::is_same_v<float, T>)
        {
            return n <= 27136;
        }
        else if constexpr(std::is_same_v<double, T>)
        {
            return n <= 20992;
        }
        else if constexpr(std::is_same_v<rocblas_float_complex, T>)
        {
            return n <= 18944;
        }
        else if constexpr(std::is_same_v<rocblas_double_complex, T>)
        {
            return n <= 12800;
        }
    }

    return n <= LARFG_SSKER_DEFAULT_MAX_N;
#else
    return n <= LARFG_SSKER_MAX_N;
#endif // LARFG_SSKER_MAX_N
}

template <typename T, typename I>
rocblas_status rocsolver_larfg_getMemorySize(const I n,
                                             const I batch_count,
                                             size_t* size_work,
                                             size_t* size_norms)
{
    *size_norms = 0;
    *size_work = 0;

    // if quick return no workspace needed
    if(n == 0 || batch_count == 0)
    {
        return rocblas_status_success;
    }

    int device;
    HIP_CHECK(hipGetDevice(&device));
    hipDeviceProp_t props;
    HIP_CHECK(hipGetDeviceProperties(&props, device));

    // if small size no workspace needed
    if(larfg_use_kernel<T>(props, n))
    {
        return rocblas_status_success;
    }

    // size of space to store norms
    *size_norms = sizeof(T) * batch_count;

    // size of re-usable workspace
    // TODO: replace with rocBLAS call
    constexpr I ROCBLAS_DOT_NB = 512;
    *size_work = n > 2 ? (n - 2) / ROCBLAS_DOT_NB + 2 : 1;
    *size_work *= sizeof(T) * batch_count;

    return rocblas_status_success;
}

template <typename T, typename I, typename U>
rocblas_status
    rocsolver_larfg_argCheck(rocblas_handle handle, const I n, const I incx, T alpha, T x, U tau)
{
    // order is important for unit tests:

    // 1. invalid/non-supported values
    // N/A

    // 2. invalid size
    if(n < 0 || incx < 1)
        return rocblas_status_invalid_size;

    // skip pointer check if querying memory size
    if(rocblas_is_device_memory_size_query(handle))
        return rocblas_status_continue;

    // 3. invalid pointers
    if((n > 1 && !x) || (n && !alpha) || (n && !tau))
        return rocblas_status_invalid_pointer;

    return rocblas_status_continue;
}

template <typename T, typename I, typename S, typename U, bool COMPLEX = rocblas_is_complex<T>>
rocblas_status rocsolver_larfg_template(rocblas_handle handle,
                                        const I n,
                                        U alpha,
                                        const rocblas_stride shifta,
                                        S* beta,
                                        const rocblas_stride shiftb,
                                        const rocblas_stride strideb,
                                        U x,
                                        const rocblas_stride shiftx,
                                        const I incx,
                                        const rocblas_stride stridex,
                                        T* tau,
                                        const rocblas_stride strideP,
                                        const I batch_count,
                                        T* work,
                                        T* norms)
{
    // TODO: How to get alpha for trace logging
    ROCSOLVER_ENTER("larfg", "n:", n, "shiftA:", shifta, "shiftX:", shiftx, "incx:", incx,
                    "bc:", batch_count);

    // quick return
    if(n == 0 || batch_count == 0)
        return rocblas_status_success;

    hipStream_t stream;
    rocblas_get_stream(handle, &stream);

    const hipDeviceProp_t* props = rocblas_internal_get_device_prop(handle);
    if(larfg_use_kernel<T>(*props, n))
    {
        // Use small-size kernel; no workspace needed.
        return larfg_run_small(handle, n, alpha, shifta, stridex, beta, shiftb, strideb, x, shiftx,
                               incx, stridex, tau, strideP, batch_count);
    }

    // everything must be executed with scalars on the device
    rocblas_pointer_mode_saver saver(handle, rocblas_pointer_mode_device);

    // compute squared norm of x
    rocblasCall_dot<COMPLEX, T>(handle, n - 1, x, shiftx, incx, stridex, x, shiftx, incx, stridex,
                                batch_count, norms, work);

    // set value of tau and beta and scaling factor for vector x
    // alpha <- beta, norms <- scaling
    ROCSOLVER_LAUNCH_KERNEL((set_taubeta<T, I>), dim3(batch_count), dim3(1), 0, stream, tau,
                            strideP, norms, alpha, shifta, stridex, beta, shiftb, strideb);

    // compute vector v=x*norms
    rocblasCall_scal<T>(handle, n - 1, norms, 1, x, shiftx, incx, stridex, batch_count);

    return rocblas_status_success;
}

template <typename T, typename I, typename U, bool COMPLEX = rocblas_is_complex<T>>
rocblas_status rocsolver_larfg_template(rocblas_handle handle,
                                        const I n,
                                        U alpha,
                                        const rocblas_stride shifta,
                                        U x,
                                        const rocblas_stride shiftx,
                                        const I incx,
                                        const rocblas_stride stridex,
                                        T* tau,
                                        const rocblas_stride strideP,
                                        const I batch_count,
                                        T* work,
                                        T* norms)
{
    using S = decltype(std::real(T{}));
    return rocsolver_larfg_template<T, I, S>(handle, n, alpha, shifta, (S*)nullptr, 0, 0, x, shiftx,
                                             incx, stridex, tau, strideP, batch_count, work, norms);
}

ROCSOLVER_END_NAMESPACE
