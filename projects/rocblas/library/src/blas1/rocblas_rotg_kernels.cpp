/* ************************************************************************
 * Copyright (C) 2016-2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
 * ies of the Software, and to permit persons to whom the Software is furnished
 * to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
 * PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
 * CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 * ************************************************************************ */

#include "rocblas_rotg_kernels.hpp"
#include "check_numerics_vector.hpp"
#include "handle.hpp"
#include "logging.hpp"

/*
template <typename T, typename U>
ROCBLAS_KERNEL_NO_BOUNDS
    rocblas_rotg_check_numerics_vector_kernel(T                         a_in,
                                              rocblas_stride            offset_a,
                                              rocblas_stride            stride_a,
                                              T                         b_in,
                                              rocblas_stride            offset_b,
                                              rocblas_stride            stride_b,
                                              U                         c_in,
                                              rocblas_stride            offset_c,
                                              rocblas_stride            stride_c,
                                              T                         s_in,
                                              rocblas_stride            offset_s,
                                              rocblas_stride            stride_s,
                                              rocblas_check_numerics_t* abnormal)
{
    auto a = load_ptr_batch(a_in, blockIdx.x, offset_a, stride_a);
    auto b = load_ptr_batch(b_in, blockIdx.x, offset_b, stride_b);
    auto c = load_ptr_batch(c_in, blockIdx.x, offset_c, stride_c);
    auto s = load_ptr_batch(s_in, blockIdx.x, offset_s, stride_s);

    //Check every element of the vectors a, b, c, s for a zero/NaN/Inf/denormal value
    if(rocblas_iszero(*a) || rocblas_iszero(*b) || rocblas_iszero(*c) || rocblas_iszero(*s))
        abnormal->has_zero = true;
    if(rocblas_isnan(*a) || rocblas_isnan(*b) || rocblas_isnan(*c) || rocblas_isnan(*s))
        abnormal->has_NaN = true;
    if(rocblas_isinf(*a) || rocblas_isinf(*b) || rocblas_isinf(*c) || rocblas_isinf(*s))
        abnormal->has_Inf = true;
    if(rocblas_isdenorm(*a) || rocblas_isdenorm(*b) || rocblas_isdenorm(*c) || rocblas_isdenorm(*s))
        abnormal->has_denorm = true;
}*/

template <typename T, typename U>
rocblas_status rocblas_rotg_check_numerics_template(const char*    function_name,
                                                    rocblas_handle handle,
                                                    T              a_in,
                                                    rocblas_stride offset_a,
                                                    rocblas_stride stride_a,
                                                    T              b_in,
                                                    rocblas_stride offset_b,
                                                    rocblas_stride stride_b,
                                                    U              c_in,
                                                    rocblas_stride offset_c,
                                                    rocblas_stride stride_c,
                                                    T              s_in,
                                                    rocblas_stride offset_s,
                                                    rocblas_stride stride_s,
                                                    int64_t        batch_count,
                                                    const int      check_numerics,
                                                    bool           is_input)
{
    if(!batch_count)
        return rocblas_status_success;

    if(rocblas_pointer_mode_device == handle->pointer_mode)
    {
        rocblas_status check_numerics_status
            = rocblas_internal_check_numerics_vector_template(function_name,
                                                              handle,
                                                              1,
                                                              a_in,
                                                              offset_a,
                                                              1,
                                                              stride_a,
                                                              batch_count,
                                                              check_numerics,
                                                              is_input);
        if(check_numerics_status != rocblas_status_success)
            return check_numerics_status;

        check_numerics_status = rocblas_internal_check_numerics_vector_template(function_name,
                                                                                handle,
                                                                                1,
                                                                                b_in,
                                                                                offset_b,
                                                                                1,
                                                                                stride_b,
                                                                                batch_count,
                                                                                check_numerics,
                                                                                is_input);
        if(check_numerics_status != rocblas_status_success)
            return check_numerics_status;

        check_numerics_status = rocblas_internal_check_numerics_vector_template(function_name,
                                                                                handle,
                                                                                1,
                                                                                c_in,
                                                                                offset_c,
                                                                                1,
                                                                                stride_c,
                                                                                batch_count,
                                                                                check_numerics,
                                                                                is_input);
        if(check_numerics_status != rocblas_status_success)
            return check_numerics_status;

        check_numerics_status = rocblas_internal_check_numerics_vector_template(function_name,
                                                                                handle,
                                                                                1,
                                                                                s_in,
                                                                                offset_s,
                                                                                1,
                                                                                stride_s,
                                                                                batch_count,
                                                                                check_numerics,
                                                                                is_input);

        return check_numerics_status;
    }
    else
    {
        //Creating structure host object
        rocblas_check_numerics_t h_abnormal;

        for(int64_t i = 0; i < batch_count; i++)
        {
            auto a = load_ptr_batch(a_in, i, offset_a, stride_a);
            auto b = load_ptr_batch(b_in, i, offset_b, stride_b);
            auto c = load_ptr_batch(c_in, i, offset_c, stride_c);
            auto s = load_ptr_batch(s_in, i, offset_s, stride_s);

            //Check every element of the x vector for a NaN/zero/Inf/denormal value
            if(rocblas_iszero(*a) || rocblas_iszero(*b) || rocblas_iszero(*c) || rocblas_iszero(*s))
                h_abnormal.has_zero = true;
            if(rocblas_isnan(*a) || rocblas_isnan(*b) || rocblas_isnan(*c) || rocblas_isnan(*s))
                h_abnormal.has_NaN = true;
            if(rocblas_isinf(*a) || rocblas_isinf(*b) || rocblas_isinf(*c) || rocblas_isinf(*s))
                h_abnormal.has_Inf = true;
            if(rocblas_isdenorm(*a) || rocblas_isdenorm(*b) || rocblas_isdenorm(*c)
               || rocblas_isdenorm(*s))
                h_abnormal.has_denorm = true;
        }

        return rocblas_check_numerics_abnormal_struct(
            function_name, check_numerics, is_input, &h_abnormal);
    }
}

#undef INST_ROTG_LAUNCHER

#ifdef INSTANTIATE_ROTG_CHECK_NUMERICS
#error INSTANTIATE_ROTG_CHECK_NUMERICS already defined
#endif

#define INSTANTIATE_ROTG_CHECK_NUMERICS(T_, U_)                           \
    template rocblas_status rocblas_rotg_check_numerics_template<T_, U_>( \
        const char*    function_name,                                     \
        rocblas_handle handle,                                            \
        T_             a_in,                                              \
        rocblas_stride offset_a,                                          \
        rocblas_stride stride_a,                                          \
        T_             b_in,                                              \
        rocblas_stride offset_b,                                          \
        rocblas_stride stride_b,                                          \
        U_             c_in,                                              \
        rocblas_stride offset_c,                                          \
        rocblas_stride stride_c,                                          \
        T_             s_in,                                              \
        rocblas_stride offset_s,                                          \
        rocblas_stride stride_s,                                          \
        int64_t        batch_count,                                       \
        const int      check_numerics,                                    \
        bool           is_input);

// instantiate for rocblas_Xrotg and rocblas_Xrotg_strided_batched
INSTANTIATE_ROTG_CHECK_NUMERICS(float*, float*)
INSTANTIATE_ROTG_CHECK_NUMERICS(double*, double*)
INSTANTIATE_ROTG_CHECK_NUMERICS(rocblas_float_complex*, float*)
INSTANTIATE_ROTG_CHECK_NUMERICS(rocblas_double_complex*, double*)

// instantiate for rocblas_Xrotg_batched
INSTANTIATE_ROTG_CHECK_NUMERICS(float* const*, float* const*)
INSTANTIATE_ROTG_CHECK_NUMERICS(double* const*, double* const*)
INSTANTIATE_ROTG_CHECK_NUMERICS(rocblas_float_complex* const*, float* const*)
INSTANTIATE_ROTG_CHECK_NUMERICS(rocblas_double_complex* const*, double* const*)

#undef INSTANTIATE_ROTG_CHECK_NUMERICS

//
// kernels and launcher

// Range the rotations scale their inputs into: the smallest normal number and the largest finite
// power of the radix
template <typename U>
__forceinline__ __device__ __host__ U rocblas_rotg_safmin()
{
    return std::numeric_limits<U>::min();
}

template <typename U>
__forceinline__ __device__ __host__ U rocblas_rotg_safmax()
{
    return 2 / std::numeric_limits<U>::min();
}

template <typename T, typename U, std::enable_if_t<!rocblas_is_complex<T>, int> = 0>
__forceinline__ __device__ __host__ void rocblas_rotg_calc(T& a, T& b, U& c, T& s)
{
    T anorm = rocblas_abs(a);
    T bnorm = rocblas_abs(b);
    if(bnorm == 0)
    {
        // b == 0: identity rotation. r = a, so a is not modified
        c = 1;
        s = 0;
        b = 0;
    }
    else if(anorm == 0)
    {
        // a == 0: the rotation swaps a and b, so r = b
        c = 0;
        s = 1;
        a = b;
        b = 1;
    }
    else
    {
        // a and b nonzero: general rotation.
        // Scale by max(|a|, |b|) rather than |a| + |b|, which can overflow when r does not
        T roe   = anorm > bnorm ? a : b;
        T scale = rocblas_abs(roe);
        scale   = scale < rocblas_rotg_safmin<T>() ? rocblas_rotg_safmin<T>() : scale;
        scale   = scale > rocblas_rotg_safmax<T>() ? rocblas_rotg_safmax<T>() : scale;
        T sa    = a / scale;
        T sb    = b / scale;
        T r     = copysign(scale * sqrt(sa * sa + sb * sb), roe);
        c       = a / r;
        s       = b / r;
        // z, returned in b, lets c and s be recovered: s when |a| > |b|, else 1 / c (1 if c == 0)
        T z = 1;
        if(anorm > bnorm)
            z = s;
        else if(c != 0)
            z = 1 / c;
        a = r;
        b = z;
    }
}

template <typename T>
__forceinline__ __device__ __host__ auto rocblas_rotg_abssq(const T& t)
{
    return std::real(t) * std::real(t) + std::imag(t) * std::imag(t);
}

template <typename T>
__forceinline__ __device__ __host__ auto rocblas_rotg_absmax(const T& t)
{
    auto re = rocblas_abs(std::real(t));
    auto im = rocblas_abs(std::imag(t));
    return re > im ? re : im;
}

// c is real and nonnegative. When a == 0, r = |b| is real and s = conj(b) / |b|; otherwise r = a / c.
// The inputs are scaled so that no intermediate result overflows or underflows unless r does.
template <typename T, typename U, std::enable_if_t<rocblas_is_complex<T>, int> = 0>
__forceinline__ __device__ __host__ void rocblas_rotg_calc(T& a, T& b, U& c, T& s)
{
    const U safmin = rocblas_rotg_safmin<U>();
    const U safmax = rocblas_rotg_safmax<U>();
    const U rtmin  = sqrt(safmin);

    auto clamp = [=](U x) { return x < safmin ? safmin : (x > safmax ? safmax : x); };

    const T f = a;
    const T g = b;
    T       r;
    if(g == T(0))
    {
        // b == 0: identity rotation, r = a
        c = 1;
        s = 0;
        r = f;
    }
    else if(f == T(0))
    {
        // a == 0: r = |b| and s = conj(b) / |b|
        c = 0;
        if(std::real(g) == 0 || std::imag(g) == 0)
        {
            // b purely real or imaginary: |b| is its largest component, computed exactly
            U d = rocblas_rotg_absmax(g);
            s   = conj(g) / d;
            r   = d;
        }
        else
        {
            U g1    = rocblas_rotg_absmax(g);
            U rtmax = sqrt(safmax / 2);
            if(g1 > rtmin && g1 < rtmax)
            {
                // |b| computed directly, without overflow or underflow
                U d = sqrt(rocblas_rotg_abssq(g));
                s   = conj(g) / d;
                r   = d;
            }
            else
            {
                // |b| very large or small: compute it with b scaled near 1
                U u  = clamp(g1);
                T gs = g / u;
                U d  = sqrt(rocblas_rotg_abssq(gs));
                s    = conj(gs) / d;
                r    = d * u;
            }
        }
    }
    else
    {
        // a and b nonzero: general rotation
        U f1    = rocblas_rotg_absmax(f);
        U g1    = rocblas_rotg_absmax(g);
        U rtmax = sqrt(safmax / 4);
        if(f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax)
        {
            // a and b in a safe range: no scaling needed
            U f2 = rocblas_rotg_abssq(f);
            U g2 = rocblas_rotg_abssq(g);
            U h2 = f2 + g2;
            if(f2 >= h2 * safmin)
            {
                // usual case: c = |a| / sqrt(|a|^2 + |b|^2) does not underflow
                c     = sqrt(f2 / h2);
                r     = f / c;
                rtmax = rtmax * 2;
                if(f2 > rtmin && h2 < rtmax)
                    s = conj(g) * (f / sqrt(f2 * h2));
                else
                    s = conj(g) * (r / h2);
            }
            else
            {
                // |a| much smaller than |b|: compute c and r so they do not underflow
                U d = sqrt(f2 * h2);
                c   = f2 / d;
                if(c >= safmin)
                    r = f / c;
                else
                    r = f * (h2 / d);
                s = conj(g) * (f / d);
            }
        }
        else
        {
            // scale g by the larger of |f| and |g|, and f separately when it is much smaller
            U u  = clamp(f1 > g1 ? f1 : g1);
            T gs = g / u;
            U g2 = rocblas_rotg_abssq(gs);
            U w, f2, h2;
            T fs;
            if(f1 / u < rtmin)
            {
                // |a| much smaller than |b|: scale a by its own size too
                U v = clamp(f1);
                w   = v / u;
                fs  = f / v;
                f2  = rocblas_rotg_abssq(fs);
                h2  = f2 * w * w + g2;
            }
            else
            {
                // a and b of similar size: scale both by u
                w  = 1;
                fs = f / u;
                f2 = rocblas_rotg_abssq(fs);
                h2 = f2 + g2;
            }
            if(f2 >= h2 * safmin)
            {
                // usual case: c = |a| / sqrt(|a|^2 + |b|^2) does not underflow
                c     = sqrt(f2 / h2);
                r     = fs / c;
                rtmax = rtmax * 2;
                if(f2 > rtmin && h2 < rtmax)
                    s = conj(gs) * (fs / sqrt(f2 * h2));
                else
                    s = conj(gs) * (r / h2);
            }
            else
            {
                // |a| much smaller than |b|: compute c and r so they do not underflow
                U d = sqrt(f2 * h2);
                c   = f2 / d;
                if(c >= safmin)
                    r = fs / c;
                else
                    r = fs * (h2 / d);
                s = conj(gs) * (fs / d);
            }
            c = c * w;
            r = r * u;
        }
    }
    a = r;
}

template <rocblas_int NB, typename T, typename U>
ROCBLAS_KERNEL(NB)
rocblas_rotg_kernel(T              a_in,
                    rocblas_stride offset_a,
                    rocblas_stride stride_a,
                    T              b_in,
                    rocblas_stride offset_b,
                    rocblas_stride stride_b,
                    U              c_in,
                    rocblas_stride offset_c,
                    rocblas_stride stride_c,
                    T              s_in,
                    rocblas_stride offset_s,
                    rocblas_stride stride_s,
                    int32_t        batch_count)
{
    int idx = blockIdx.x * NB + threadIdx.x;
    if(idx >= batch_count)
        return;

    auto a = load_ptr_batch(a_in, idx, offset_a, stride_a);
    auto b = load_ptr_batch(b_in, idx, offset_b, stride_b);
    auto c = load_ptr_batch(c_in, idx, offset_c, stride_c);
    auto s = load_ptr_batch(s_in, idx, offset_s, stride_s);
    rocblas_rotg_calc(*a, *b, *c, *s);
}

template <typename API_INT, typename T, typename U>
rocblas_status rocblas_internal_rotg_launcher(rocblas_handle handle,
                                              T              a_in,
                                              rocblas_stride offset_a,
                                              rocblas_stride stride_a,
                                              T              b_in,
                                              rocblas_stride offset_b,
                                              rocblas_stride stride_b,
                                              U              c_in,
                                              rocblas_stride offset_c,
                                              rocblas_stride stride_c,
                                              T              s_in,
                                              rocblas_stride offset_s,
                                              rocblas_stride stride_s,
                                              API_INT        batch_count)
{
    if(batch_count <= 0)
        return rocblas_status_success;

    if(rocblas_pointer_mode_device == handle->pointer_mode)
    {
        static constexpr int NB = 32; // non batched use so keep small
        dim3                 blocks((batch_count - 1) / NB + 1);
        dim3                 threads(NB);

        ROCBLAS_LAUNCH_KERNEL(rocblas_rotg_kernel<NB>,
                              blocks,
                              threads,
                              0,
                              handle->get_stream(),
                              a_in,
                              offset_a,
                              stride_a,
                              b_in,
                              offset_b,
                              stride_b,
                              c_in,
                              offset_c,
                              stride_c,
                              s_in,
                              offset_s,
                              stride_s,
                              (int32_t)batch_count);
    }
    else
    {
        // TODO: make this faster for a large number of batches.
        for(int i = 0; i < batch_count; i++)
        {
            auto a = load_ptr_batch(a_in, i, offset_a, stride_a);
            auto b = load_ptr_batch(b_in, i, offset_b, stride_b);
            auto c = load_ptr_batch(c_in, i, offset_c, stride_c);
            auto s = load_ptr_batch(s_in, i, offset_s, stride_s);

            rocblas_rotg_calc(*a, *b, *c, *s);
        }
    }

    return rocblas_status_success;
}

// If there are any changes in template parameters in the files *rotg*.cpp
// instantiations below will need to be manually updated to match the changes.

#ifdef INST_ROTG_LAUNCHER
#error INST_ROTG_LAUNCHER already defined
#endif

#define INST_ROTG_LAUNCHER(API_INT_, T_, U_)                                  \
    template rocblas_status rocblas_internal_rotg_launcher<API_INT_, T_, U_>( \
        rocblas_handle handle,                                                \
        T_             a_in,                                                  \
        rocblas_stride offset_a,                                              \
        rocblas_stride stride_a,                                              \
        T_             b_in,                                                  \
        rocblas_stride offset_b,                                              \
        rocblas_stride stride_b,                                              \
        U_             c_in,                                                  \
        rocblas_stride offset_c,                                              \
        rocblas_stride stride_c,                                              \
        T_             s_in,                                                  \
        rocblas_stride offset_s,                                              \
        rocblas_stride stride_s,                                              \
        API_INT_       batch_count);

// instantiate for rocblas_Xrotg and rocblas_Xrotg_strided_batched
INST_ROTG_LAUNCHER(rocblas_int, float*, float*)
INST_ROTG_LAUNCHER(rocblas_int, double*, double*)
INST_ROTG_LAUNCHER(rocblas_int, rocblas_float_complex*, float*)
INST_ROTG_LAUNCHER(rocblas_int, rocblas_double_complex*, double*)

// instantiate for rocblas_Xrotg_batched
INST_ROTG_LAUNCHER(rocblas_int, float* const*, float* const*)
INST_ROTG_LAUNCHER(rocblas_int, double* const*, double* const*)
INST_ROTG_LAUNCHER(rocblas_int, rocblas_float_complex* const*, float* const*)
INST_ROTG_LAUNCHER(rocblas_int, rocblas_double_complex* const*, double* const*)
