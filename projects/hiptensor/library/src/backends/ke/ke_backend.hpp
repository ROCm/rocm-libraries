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

// The KE backend: hipTensor's own kernel engine. Its kernels are HIP C++ templates compiled into
// the library for every target of GPU_TARGETS (device/), selected and parametrized on the host at
// plan creation. Select it with HIPTENSOR_BACKEND=ke. It serves permutations, elementwise
// binary and trinary operations, reductions and contractions so far; it declines trinary
// contractions, which the fallback backend then serves.

#ifndef HIPTENSOR_BACKENDS_KE_KE_BACKEND_HPP
#define HIPTENSOR_BACKENDS_KE_KE_BACKEND_HPP

#include <memory>

#include "../common/backend.hpp"

namespace hiptensor
{
    namespace ke
    {
        inline constexpr uint32_t kKernelAbi = 1u;

        std::unique_ptr<backend::IBackend> makeKeBackend();
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_KE_BACKEND_HPP
