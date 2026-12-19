/*! \file */
/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

//
// Shared helpers for the host-path unit tests (rocsparse-unit-test-device).
//
// These tests drive the public C API so they exercise the HOST dispatch and
// validation code that rocSPARSE code coverage counts (coverage is host-only).
// They require a GPU (create a handle, allocate device memory, may launch
// kernels through the public API).
//
#pragma once

#include "../include/rocsparse_clients_log.hpp"
#include "rocsparse.h"

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

// gtest reports what() for an exception that escapes a test body, so the message
// names the failing call.
inline void unit_test_throw_hip_error(const char* call, hipError_t status)
{
    if(status == hipSuccess)
    {
        return;
    }

    // Consume the error so that it is not reported again by the next test.
    (void)hipGetLastError();

    std::ostringstream message;
    message << call << " failed: " << hipGetErrorString(status) << " (" << static_cast<int>(status)
            << ")";
    throw std::runtime_error(message.str());
}

inline void unit_test_throw_rocsparse_error(const char* call, rocsparse_status status)
{
    if(status == rocsparse_status_success)
    {
        return;
    }

    std::ostringstream message;
    message << call << " failed: " << rocsparse_get_status_name(status) << " ("
            << static_cast<int>(status) << ")";
    throw std::runtime_error(message.str());
}

namespace rocsparse_ut
{
// A failed call leaves its error pending, so consume it before the assert
// returns; otherwise a later hipGetLastError() blames the wrong call.
#define UT_CHECK_HIP(cmd)                                                             \
    do                                                                                \
    {                                                                                 \
        hipError_t status_ = (cmd);                                                   \
        if(status_ != hipSuccess)                                                     \
        {                                                                             \
            (void)hipGetLastError();                                                  \
        }                                                                             \
        ASSERT_EQ(status_, hipSuccess) << #cmd << ": " << hipGetErrorString(status_); \
    } while(0)

#define UT_EXPECT_ROC(cmd, expected) EXPECT_EQ((cmd), (expected))

    // ----- type <-> enum mappings -------------------------------------------
    template <typename T>
    rocsparse_datatype dt_of();
    template <>
    inline rocsparse_datatype dt_of<float>()
    {
        return rocsparse_datatype_f32_r;
    }
    template <>
    inline rocsparse_datatype dt_of<double>()
    {
        return rocsparse_datatype_f64_r;
    }
    template <>
    inline rocsparse_datatype dt_of<rocsparse_float_complex>()
    {
        return rocsparse_datatype_f32_c;
    }
    template <>
    inline rocsparse_datatype dt_of<rocsparse_double_complex>()
    {
        return rocsparse_datatype_f64_c;
    }
    template <>
    inline rocsparse_datatype dt_of<_Float16>()
    {
        return rocsparse_datatype_f16_r;
    }
    template <>
    inline rocsparse_datatype dt_of<rocsparse_bfloat16>()
    {
        return rocsparse_datatype_bf16_r;
    }
    template <>
    inline rocsparse_datatype dt_of<int8_t>()
    {
        return rocsparse_datatype_i8_r;
    }
    template <>
    inline rocsparse_datatype dt_of<int32_t>()
    {
        return rocsparse_datatype_i32_r;
    }

    template <typename I>
    rocsparse_indextype it_of();
    template <>
    inline rocsparse_indextype it_of<int32_t>()
    {
        return rocsparse_indextype_i32;
    }
    template <>
    inline rocsparse_indextype it_of<int64_t>()
    {
        return rocsparse_indextype_i64;
    }

    template <typename T>
    T scalar(float v)
    {
        return static_cast<T>(v);
    }
    template <>
    inline rocsparse_float_complex scalar<rocsparse_float_complex>(float v)
    {
        return rocsparse_float_complex(v, 0.0f);
    }
    template <>
    inline rocsparse_double_complex scalar<rocsparse_double_complex>(float v)
    {
        return rocsparse_double_complex(v, 0.0);
    }
    template <>
    inline _Float16 scalar<_Float16>(float v)
    {
        return static_cast<_Float16>(v);
    }
    template <>
    inline rocsparse_bfloat16 scalar<rocsparse_bfloat16>(float v)
    {
        return rocsparse_bfloat16(v);
    }

    // ----- NaN probes ---------------------------------------------------------
    // A quiet NaN of type T (both parts for a complex type). Used to pre-fill an
    // output that is overwritten without being read (beta == 0: the BLAS convention
    // these tests enforce; the rocSPARSE headers do not state it), or inputs that must
    // not be read (A and x when alpha == 0 and beta == 1). A NaN in the result shows
    // that the buffer was read.
    template <typename T>
    inline T nan_of()
    {
        return scalar<T>(std::numeric_limits<float>::quiet_NaN());
    }
    template <>
    inline rocsparse_float_complex nan_of<rocsparse_float_complex>()
    {
        const float nan = std::numeric_limits<float>::quiet_NaN();
        return rocsparse_float_complex(nan, nan);
    }
    template <>
    inline rocsparse_double_complex nan_of<rocsparse_double_complex>()
    {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        return rocsparse_double_complex(nan, nan);
    }

    // True when the value (either part of a complex value) is NaN.
    template <typename T>
    inline bool has_nan(const T& v)
    {
        return std::isnan(static_cast<double>(v));
    }
    inline bool has_nan(const rocsparse_float_complex& v)
    {
        return std::isnan(std::real(v)) || std::isnan(std::imag(v));
    }
    inline bool has_nan(const rocsparse_double_complex& v)
    {
        return std::isnan(std::real(v)) || std::isnan(std::imag(v));
    }

    // ----- tiny device buffer RAII ------------------------------------------
    // Both constructors throw std::runtime_error if hipMalloc or hipMemcpy fails,
    // so ptr is null only for an empty buffer.
    template <typename T>
    struct device_vector
    {
        T*     ptr = nullptr;
        size_t n   = 0;

        device_vector() = default;
        explicit device_vector(const std::vector<T>& host)
        {
            n = host.size();
            unit_test_throw_hip_error("hipMalloc", hipMalloc(&ptr, n * sizeof(T)));
            const hipError_t copy_status
                = hipMemcpy(ptr, host.data(), n * sizeof(T), hipMemcpyHostToDevice);
            if(copy_status != hipSuccess)
            {
                rocsparse_clients_log_hip_error("hipFree", hipFree(ptr));
                unit_test_throw_hip_error("hipMemcpy", copy_status);
            }
        }
        explicit device_vector(size_t count)
            : n(count)
        {
            unit_test_throw_hip_error("hipMalloc", hipMalloc(&ptr, n * sizeof(T)));
        }
        device_vector(const device_vector&) = delete;
        device_vector& operator=(const device_vector&) = delete;
        ~device_vector()
        {
            if(ptr)
                rocsparse_clients_log_hip_error("hipFree", hipFree(ptr));
        }
        operator T*() const
        {
            return ptr;
        }
    };

    // ----- device -> host readback ------------------------------------------
    // Copies `count` elements from a device pointer into a host vector so tests
    // can assert on the *numerical output* of a routine (not just its status).
    template <typename T>
    std::vector<T> to_host(const T* device_ptr, size_t count)
    {
        std::vector<T> host(count);
        if(count > 0 && device_ptr != nullptr)
        {
            unit_test_throw_hip_error(
                "hipMemcpy",
                hipMemcpy(host.data(), device_ptr, count * sizeof(T), hipMemcpyDeviceToHost));
        }
        return host;
    }

    template <typename T>
    std::vector<T> to_host(const device_vector<T>& d)
    {
        return to_host<T>(d.ptr, d.n);
    }

    // ----- fixture owning a handle ------------------------------------------
    class HandleTest : public ::testing::Test
    {
    protected:
        rocsparse_handle handle = nullptr;
        void             SetUp() override
        {
            ASSERT_EQ(rocsparse_create_handle(&handle), rocsparse_status_success);
        }
        void TearDown() override
        {
            if(handle)
                EXPECT_EQ(rocsparse_destroy_handle(handle), rocsparse_status_success);
        }
    };

    // ========================================================================
    // Device test-kernel harness (shared by the internal-routine device tests)
    // ========================================================================
    //
    // rocSPARSE's device building blocks (block/warp collectives, shuffles,
    // segmented reductions, ...) are ROCSPARSE_DEVICE_ILF functions declared in
    // library/src/include/rocsparse_common.hpp and the level-* device headers.
    // They are meant to be *called from inside a kernel*, so a unit test cannot
    // call them directly from the host. The proven pattern (see
    // unit_test_device_level1.cpp) is:
    //
    //   1. Write a thin __global__ wrapper in your test TU that calls the
    //      internal device function and stores its result into a device buffer.
    //   2. Launch that wrapper on ONE block (or ONE warp) with tiny inputs.
    //   3. Read the result back with rocsparse_ut::to_host and assert on it.
    //
    // The helpers below remove the launch/synchronize boilerplate. They are
    // header-only and only compiled when the including TU is built as HIP device
    // code (the rocsparse-unit-test-device target); on the host-only
    // rocsparse-unit-test target only the runtime warp-size accessor is defined.
    //
    // ------------------------------------------------------------------------
    // Warp-size accessors
    // ------------------------------------------------------------------------
    // rocSPARSE's warp collectives are templated on the wavefront size (32 or
    // 64). Tests must NOT hard-code or skip a wavefront: they instantiate the
    // building block for BOTH 32 and 64 (so the wave64 instantiation is compiled
    // and validated by CI's wave64 parts, gfx94x/gfx950) and, at run time,
    // launch the instantiation matching the active device (see
    // launch_warp_by_size / device_warp_size below).
    //
    // `device_warp_size()` (below) is the runtime wavefront size of the active
    // device and is the value tests dispatch on.

    // Runtime wavefront size of the active HIP device (32 on gfx1201, 64 on
    // wave64 parts). Returns 0 if the device cannot be queried.
    inline int device_warp_size()
    {
        int             dev   = 0;
        hipDeviceProp_t props = {};
        if(hipGetDevice(&dev) != hipSuccess)
            return 0;
        if(hipGetDeviceProperties(&props, dev) != hipSuccess)
            return 0;
        return props.warpSize;
    }

    // True on gfx8 / gfx9, where the rocsparse::wfreduce_* routines are built on
    // DPP row_shr / row_bcast steps (ROCSPARSE_USE_MOVE_DPP). Those leave the
    // result only in the TOP lanes of the wavefront: lane wf-1 for
    // wfreduce_sum / _max / _min, and the last SUB lanes for
    // wfreduce_partial_sum<WFSIZE, SUB> (the lanes callers read). On every other
    // architecture the shuffle-based variants return the result in every lane.
    // ROCSPARSE_USE_MOVE_DPP only exists in the device pass, so the host tests
    // select the architecture from the device name instead.
    inline bool device_uses_dpp_wfreduce()
    {
        static const bool uses_dpp = [] {
            int             dev   = 0;
            hipDeviceProp_t props = {};
            if(hipGetDevice(&dev) != hipSuccess
               || hipGetDeviceProperties(&props, dev) != hipSuccess)
                return false;
            return std::strncmp(props.gcnArchName, "gfx8", 4) == 0
                   || std::strncmp(props.gcnArchName, "gfx9", 4) == 0;
        }();

        return uses_dpp;
    }

    // First lane of a wavefront of `wf` lanes whose wfreduce_* result is
    // specified for a reduction leaving `sub` result lanes (sub == 1 for
    // sum / max / min): lane 0 (every lane) on the shuffle path, lane wf-sub on
    // the DPP path. Check lanes [first, wf).
    inline uint32_t wfreduce_first_valid_lane(uint32_t wf, uint32_t sub)
    {
        return device_uses_dpp_wfreduce() ? wf - sub : 0;
    }

#ifdef __HIPCC__
    // ------------------------------------------------------------------------
    // Single-block / single-warp launch helpers
    // ------------------------------------------------------------------------
    // Launch `kernel` (a __global__ wrapper, or any callable usable with
    // hipLaunchKernelGGL) on exactly ONE block of `block_dim` threads, forward
    // `args...`, then hipDeviceSynchronize(). Returns the first non-success
    // hipError_t (launch error or sync error), else hipSuccess. Pair with
    // rocsparse_ut::to_host to read results back.
    //
    // Usage (inside a device test TU):
    //
    //   __global__ void k_reduce(const float* in, float* out)
    //   { *out = rocsparse::blockreduce_sum<256>(threadIdx.x, in[threadIdx.x]); }
    //
    //   rocsparse_ut::device_vector<float> d_in(host_in), d_out(size_t{1});
    //   ASSERT_EQ(rocsparse_ut::launch_single_block(k_reduce, 256, d_in.ptr, d_out.ptr),
    //             hipSuccess);
    //   EXPECT_FLOAT_EQ(rocsparse_ut::to_host(d_out)[0], expected);
    template <typename Kernel, typename... Args>
    hipError_t launch_single_block(Kernel kernel, unsigned int block_dim, Args... args)
    {
        // Clear any error left pending by an earlier test, so it isn't blamed on this launch.
        (void)hipGetLastError();
        hipLaunchKernelGGL(kernel, dim3(1), dim3(block_dim), 0, 0, args...);
        const hipError_t launch = hipGetLastError();
        if(launch != hipSuccess)
            return launch;
        return hipDeviceSynchronize();
    }

    // Launch `kernel` on exactly ONE warp (block of device_warp_size() threads).
    // Convenient for warp-collective wrappers (wfreduce_*, shfl_*, ...).
    template <typename Kernel, typename... Args>
    hipError_t launch_single_warp(Kernel kernel, Args... args)
    {
        const int ws = device_warp_size();
        return launch_single_block(kernel, static_cast<unsigned int>(ws > 0 ? ws : 32), args...);
    }

    // ------------------------------------------------------------------------
    // Runtime wavefront-size dispatch for warp collectives
    // ------------------------------------------------------------------------
    // `k32` and `k64` are the WFSIZE==32 and WFSIZE==64 instantiations of a
    // warp-collective __global__ wrapper. BOTH are referenced here, so both are
    // compiled: CI's wave64 parts (gfx94x/gfx950) compile AND run the 64-lane
    // path, this wave32 card compiles both and runs the 32-lane path. At run
    // time we launch exactly one wavefront of the *device's* width and dispatch
    // to the matching instantiation -- no wavefront is skipped. Returns
    // hipErrorInvalidValue if the device reports an unsupported wavefront size.
    template <typename Kernel32, typename Kernel64, typename... Args>
    hipError_t launch_warp_by_size(Kernel32 k32, Kernel64 k64, Args... args)
    {
        const int ws = device_warp_size();
        if(ws == 64)
            return launch_single_block(k64, 64u, args...);
        if(ws == 32)
            return launch_single_block(k32, 32u, args...);
        return hipErrorInvalidValue;
    }
#endif // __HIPCC__

    // setenv / unsetenv do not exist on Windows.
    inline void set_env(const char* name, const char* value)
    {
#ifdef _WIN32
        (void)_putenv_s(name, value);
#else
        (void)::setenv(name, value, 1);
#endif
    }

    inline void unset_env(const char* name)
    {
#ifdef _WIN32
        (void)_putenv_s(name, "");
#else
        (void)::unsetenv(name);
#endif
    }

    // Sets an environment variable for the lifetime of the object and restores the
    // previous state afterwards, also when an ASSERT_* returns early.
    class scoped_env
    {
    public:
        scoped_env(const char* name, const char* value)
            : m_name(name)
        {
            if(const char* old = std::getenv(name))
            {
                m_had_old = true;
                m_old     = old;
            }
            set_env(name, value);
        }

        ~scoped_env()
        {
            if(m_had_old)
            {
                set_env(m_name.c_str(), m_old.c_str());
            }
            else
            {
                unset_env(m_name.c_str());
            }
        }

        scoped_env(const scoped_env&) = delete;
        scoped_env& operator=(const scoped_env&) = delete;

    private:
        std::string m_name;
        std::string m_old;
        bool        m_had_old = false;
    };

    // A file in the system temporary directory (/tmp on Linux). The process id is
    // part of the name so concurrent runs of the same binary do not collide.
    inline std::string temp_file_path(const char* name)
    {
#ifdef _WIN32
        const auto pid = static_cast<long>(_getpid());
#else
        const auto pid = static_cast<long>(::getpid());
#endif
        return (std::filesystem::temp_directory_path()
                / (std::string(name) + "." + std::to_string(pid)))
            .string();
    }
} // namespace rocsparse_ut
