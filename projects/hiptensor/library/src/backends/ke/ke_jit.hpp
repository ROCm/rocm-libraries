/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
 *******************************************************************************/

// The JIT of the KE backend (HIPTENSOR_ENABLE_KE_JIT).
//
// Plans created with HIPTENSOR_JIT_MODE_DEFAULT replace the generic elementwise kernel
// (permutations, elementwise binary and trinary operations) by one specialized to the problem:
// the device code of the AOT kernel (device/ke_ew_kernel.hpp) with the extents, strides, data
// types and operators as constants, compiled with hipRTC from the device headers embedded in the
// library. The kernels are kept in the backend's kernel cache (kpack/kernel_cache.hpp), which the
// kernel cache files and HIPTENSOR_KERNEL_CACHE_DIR also fill. A launch that does not specialize
// keeps the AOT kernel. HIPTENSOR_KE_JIT=0 turns the JIT off; HIPTENSOR_KE_JIT_NO_COMPILE=1 serves
// only kernels already in the caches.

#ifndef HIPTENSOR_BACKENDS_KE_KE_JIT_HPP
#define HIPTENSOR_BACKENDS_KE_KE_JIT_HPP

#include <string>

#include <hip/hip_runtime_api.h>

#include "../common/backend.hpp"
#include "ke_ew_plan.hpp"

struct hiptensorPlanPreference;

namespace hiptensor
{
    namespace ke
    {
        // Whether plans of `pref` specialize their kernels: HIPTENSOR_JIT_MODE_DEFAULT, in a
        // library built with the JIT, unless HIPTENSOR_KE_JIT=0.
        bool jitRequested(hiptensorPlanPreference const* pref);

        // A specialized kernel, and how it was had ("compiled", "memory", "file" or
        // "directory").
        struct JitKernel
        {
            hipFunction_t function = nullptr;
            std::string   specKey;
            std::string   how;
            double        compileMs = 0.0;
        };

        // The specialized kernel of a generic elementwise launch; false with `reason` when it
        // has none (the launch keeps the AOT kernel).
        bool jitElementwise(EwPlan const&             plan,
                            backend::DeviceKey const& device,
                            JitKernel&                out,
                            std::string&              reason);

        // Launches a specialized elementwise kernel: grid workgroups of kEwBlock threads.
        hipError_t launchJitElementwise(hipFunction_t function,
                                        EwArgs const& args,
                                        uint32_t      grid,
                                        hipStream_t   stream);

        // The kernel cache files of the device's ISA (hiptensorWriteKernelCacheToFile /
        // hiptensorReadKernelCacheFromFile).
        hiptensorStatus_t writeJitCache(backend::DeviceKey const& device, char const* fileName);
        hiptensorStatus_t readJitCache(backend::DeviceKey const& device, char const* fileName);
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_KE_JIT_HPP
