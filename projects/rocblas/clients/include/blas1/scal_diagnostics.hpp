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
//   - whether the device-side batch pointer array matches the host's view,
//   - whether the result reads back correctly via pinned memory or a GPU kernel,
//   - the driver/firmware/runtime stack (also printed once at startup).
// Nothing else is printed when results match, so passing runs are unaffected.
//
// DIAGNOSTIC BRANCH ONLY - not intended to be merged.

#include "testing_common.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <string>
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

    inline std::string read_sysfs(const std::string& path)
    {
        std::ifstream f(path);
        std::string   s;
        if(!f || !std::getline(f, s))
            return "n/a";
        return s;
    }

    //! One line describing the software/firmware stack the test is running on.
    //! Printed once at rocblas-test startup and again before failure diagnostics.
    inline void print_env(const char* where)
    {
        int  rt_ver = 0, drv_ver = 0, dev = 0;
        auto rt_err  = hipRuntimeGetVersion(&rt_ver);
        auto drv_err = hipDriverGetVersion(&drv_ver);
        auto dev_err = hipGetDevice(&dev);

        hipDeviceProp_t prop{};
        bool have_prop = dev_err == hipSuccess && hipGetDeviceProperties(&prop, dev) == hipSuccess;

        char pci[32] = "n/a";
        if(have_prop)
            snprintf(pci,
                     sizeof(pci),
                     "%04x:%02x:%02x.0",
                     prop.pciDomainID,
                     prop.pciBusID,
                     prop.pciDeviceID);
        std::string sys = std::string("/sys/bus/pci/devices/") + pci;

        const char* sdma_env = getenv("HSA_ENABLE_SDMA");

        rocblas_cout << "ROCBLAS-1467 env [" << where
                     << "]: HSA_ENABLE_SDMA=" << (sdma_env ? sdma_env : "unset")
                     << " hip_runtime=" << (rt_err == hipSuccess ? std::to_string(rt_ver) : "n/a")
                     << " hip_driver=" << (drv_err == hipSuccess ? std::to_string(drv_ver) : "n/a")
                     << " amdgpu=" << read_sysfs("/sys/module/amdgpu/version")
                     << " device=" << (have_prop ? prop.name : "n/a")
                     << " arch=" << (have_prop ? prop.gcnArchName : "n/a") << " pci=" << pci
                     << " sdma_fw=" << read_sysfs(sys + "/fw_version/sdma_fw_version")
                     << " mec_fw=" << read_sysfs(sys + "/fw_version/mec_fw_version")
                     << " vbios=" << read_sysfs(sys + "/vbios_version") << std::endl;
    }

    //! After a mismatch, read the device result back through two other paths and
    //! classify each the same way as report():
    //!   readback_pinned_d2h : hipMemcpy device->pinned host buffer (different copy
    //!                         path than the pageable copy used by the test).
    //!   readback_gpu_kernel : a GPU kernel (rocblas_copy) reads x through the cache
    //!                         hierarchy into a contiguous device buffer, then D2H.
    //! If the kernel read is CLEAN while host copies are bad, the correct data is held
    //! in GPU caches but not visible to the copy engine.
    template <typename T, typename U, typename DPTR, typename CPU, typename ORIG, typename ALPHA>
    void report_readback_paths(const char*    api,
                               rocblas_handle handle,
                               int64_t        N,
                               int64_t        incx,
                               int64_t        batch_count,
                               DPTR           dptr,
                               CPU            cpu,
                               ORIG           orig,
                               ALPHA          alpha)
    {
        print_env("at failure");

        const size_t nmemb = 1 + size_t(N - 1) * incx;
        const size_t bytes = nmemb * sizeof(T);

        // 1. Pinned host buffer
        {
            std::vector<T*> pinned(batch_count, nullptr);
            bool            ok = true;
            for(int64_t b = 0; b < batch_count && ok; b++)
            {
                hipError_t err = hipHostMalloc((void**)&pinned[b], bytes, hipHostMallocDefault);
                if(err == hipSuccess)
                    err = hipMemcpy(pinned[b], dptr(b), bytes, hipMemcpyDeviceToHost);
                if(err != hipSuccess)
                {
                    rocblas_cout << "ROCBLAS-1467 " << api
                                 << " readback_pinned_d2h failed: " << hipGetErrorString(err)
                                 << std::endl;
                    ok = false;
                }
            }
            if(ok)
                report<T, U>(
                    api,
                    "readback_pinned_d2h",
                    N,
                    incx,
                    batch_count,
                    cpu,
                    [&](int64_t b) { return (const T*)pinned[b]; },
                    orig,
                    alpha,
                    true);
            for(auto p : pinned)
                if(p)
                    (void)hipHostFree(p);
        }

        // 2. GPU kernel read (rocblas_copy, strided -> contiguous) then D2H
        {
            T* dtmp = nullptr;
            if(hipMalloc((void**)&dtmp, size_t(N) * sizeof(T)) != hipSuccess)
            {
                rocblas_cout << "ROCBLAS-1467 " << api << " readback_gpu_kernel: hipMalloc failed"
                             << std::endl;
                return;
            }
            std::vector<T>              contig(N);
            std::vector<std::vector<T>> strided(batch_count, std::vector<T>(nmemb));
            bool                        ok = true;
            for(int64_t b = 0; b < batch_count && ok; b++)
            {
                rocblas_status st
                    = rocblas_copy<T>(handle, rocblas_int(N), dptr(b), rocblas_int(incx), dtmp, 1);
                hipError_t err = hipDeviceSynchronize();
                if(err == hipSuccess)
                    err = hipMemcpy(contig.data(), dtmp, N * sizeof(T), hipMemcpyDeviceToHost);
                if(st != rocblas_status_success || err != hipSuccess)
                {
                    rocblas_cout << "ROCBLAS-1467 " << api
                                 << " readback_gpu_kernel failed: " << rocblas_status_to_string(st)
                                 << " / " << hipGetErrorString(err) << std::endl;
                    ok = false;
                    break;
                }
                for(int64_t i = 0; i < N; i++)
                    strided[b][i * incx] = contig[i];
            }
            if(ok)
                report<T, U>(
                    api,
                    "readback_gpu_kernel",
                    N,
                    incx,
                    batch_count,
                    cpu,
                    [&](int64_t b) { return (const T*)strided[b].data(); },
                    orig,
                    alpha,
                    true);
            (void)hipFree(dtmp);
        }
    }
}
