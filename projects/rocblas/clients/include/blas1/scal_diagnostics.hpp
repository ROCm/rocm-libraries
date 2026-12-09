/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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

#pragma once

// Diagnostics for intermittent scal unit-check failures seen in CI (ROCBLAS-1467).
//
// In CI the failing GPU values equal the *unscaled* input, identically for the host
// and device pointer-mode checks. These helpers run just before the regular unit
// check and, only when a mismatch is found, print enough detail to tell apart:
//   - which batches are affected and whether the bad range is contiguous,
//   - whether bad values are unscaled input, scaled twice, or something else,
//   - whether a second device->host copy after hipDeviceSynchronize() is still bad
//     (kernel never wrote) or now correct (first copy was stale),
//   - whether the device-side batch pointer array matches the host's view.
// Nothing is printed when results match, so passing runs are unaffected.

#include "testing_common.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <vector>

namespace scal_diag
{
    template <typename T>
    bool near_equal(const T& a, const T& b)
    {
        using R          = std::decay_t<decltype(std::real(a))>;
        const double tol = 8.0 * double(std::numeric_limits<R>::epsilon());

        auto close = [tol](double x, double y) {
            if(std::isnan(x) || std::isnan(y))
                return std::isnan(x) && std::isnan(y);
            return std::abs(x - y) <= tol * std::max({std::abs(x), std::abs(y), 1.0});
        };
        return close(double(std::real(a)), double(std::real(b)))
               && close(double(std::imag(a)), double(std::imag(b)));
    }

    template <typename T>
    void print_value(const T& v)
    {
        rocblas_cout << "(" << double(std::real(v)) << "," << double(std::imag(v)) << ")";
    }

    //! Compare GPU results against the CPU reference and classify mismatches.
    //! cpu(b), gpu(b), orig(b) return const T* to batch b; alpha(b) returns the U alpha
    //! used for batch b. Returns true when at least one element mismatched. When
    //! print_clean is set, a CLEAN line is printed if nothing mismatched.
    template <typename T, typename U, typename CPU, typename GPU, typename ORIG, typename ALPHA>
    bool report(const char* api,
                const char* mode,
                int64_t     N,
                int64_t     incx,
                int64_t     batch_count,
                CPU         cpu,
                GPU         gpu,
                ORIG        orig,
                ALPHA       alpha,
                bool        print_clean = false)
    {
        constexpr int64_t max_batch_lines  = 16;
        constexpr int     max_sample_lines = 3;

        int64_t total_bad = 0, bad_batches = 0, lines = 0;

        for(int64_t b = 0; b < batch_count; b++)
        {
            const T* c = cpu(b);
            const T* g = gpu(b);
            const T* o = orig(b);
            U        a = alpha(b);

            int64_t bad = 0, first = -1, last = -1, unscaled = 0, twice = 0, other = 0;
            int     samples = 0;

            for(int64_t i = 0; i < N; i++)
            {
                int64_t idx = i * incx;
                if(near_equal(c[idx], g[idx]))
                    continue;

                if(first < 0)
                    first = i;
                last = i;
                bad++;

                T twice_scaled = T(a * (a * o[idx]));
                if(near_equal(g[idx], o[idx]))
                    unscaled++;
                else if(near_equal(g[idx], twice_scaled))
                    twice++;
                else
                    other++;

                if(bad_batches < max_batch_lines && samples < max_sample_lines)
                {
                    if(samples == 0)
                    {
                        rocblas_cout << "ROCBLAS-1467 " << api << " [" << mode << "] batch " << b
                                     << " samples:" << std::endl;
                    }
                    rocblas_cout << "    i=" << i << " cpu=";
                    print_value(c[idx]);
                    rocblas_cout << " gpu=";
                    print_value(g[idx]);
                    rocblas_cout << " input=";
                    print_value(o[idx]);
                    rocblas_cout << std::endl;
                    samples++;
                }
            }

            if(bad)
            {
                total_bad += bad;
                if(lines++ < max_batch_lines)
                {
                    rocblas_cout << "ROCBLAS-1467 " << api << " [" << mode << "] batch " << b
                                 << ": bad=" << bad << "/" << N << " first_i=" << first
                                 << " last_i=" << last
                                 << " contiguous=" << (last - first + 1 == bad ? "yes" : "no")
                                 << " unscaled=" << unscaled << " scaled_twice=" << twice
                                 << " other=" << other << std::endl;
                }
                bad_batches++;
            }
        }

        if(total_bad)
        {
            rocblas_cout << "ROCBLAS-1467 " << api << " [" << mode << "] SUMMARY: N=" << N
                         << " incx=" << incx << " batch_count=" << batch_count
                         << " bad_batches=" << bad_batches << " total_bad=" << total_bad
                         << std::endl;
        }
        else if(print_clean)
        {
            rocblas_cout << "ROCBLAS-1467 " << api << " [" << mode
                         << "] CLEAN: all values match the CPU reference" << std::endl;
        }
        return total_bad != 0;
    }

    //! For pointer-array batched vectors: compare the device-resident pointer array
    //! against the host's copy of the batch pointers and print both.
    template <typename T>
    void report_device_pointer_array(const char* api, device_batch_vector<T>& dx)
    {
        int64_t         bc = dx.batch_count();
        std::vector<T*> ptrs(bc);
        hipError_t      err
            = hipMemcpy(ptrs.data(), dx.ptr_on_device(), bc * sizeof(T*), hipMemcpyDeviceToHost);
        if(err != hipSuccess)
        {
            rocblas_cout << "ROCBLAS-1467 " << api
                         << " pointer array readback failed: " << hipGetErrorString(err)
                         << std::endl;
            return;
        }
        for(int64_t b = 0; b < bc && b < 16; b++)
        {
            T* host_view = dx[rocblas_int(b)];
            rocblas_cout << "ROCBLAS-1467 " << api << " batch " << b
                         << " host_view_ptr=" << (const void*)host_view
                         << " device_array_ptr=" << (const void*)ptrs[b]
                         << (ptrs[b] == host_view ? "" : "  <-- MISMATCH") << std::endl;
        }
    }
}
