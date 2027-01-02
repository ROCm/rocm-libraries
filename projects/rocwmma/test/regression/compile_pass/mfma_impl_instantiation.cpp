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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/
// Explicit instantiations of the MFMA backend for accumulators smaller than 32 bits.
// They instantiate every member of the wrapper that converts the accumulator to 32
// bits. Its KPerMma member referred to a member that no MFMA operation defines, so
// they failed to compile (ROCM-37582). Other targets compile an empty file.
#include <rocwmma/rocwmma.hpp>

#if ROCWMMA_ARCH_GFX9
namespace rocwmma
{
    template struct detail::amdgcn_mfma<float16_t, float16_t, float16_t, 16u, 16u, 16u>;
    template struct detail::amdgcn_mfma<float16_t, float16_t, float16_t, 32u, 32u, 8u>;

#if ROCWMMA_ARCH_GFX90A || ROCWMMA_ARCH_GFX942 || ROCWMMA_ARCH_GFX950
    template struct detail::amdgcn_mfma<bfloat16_t, bfloat16_t, bfloat16_t, 16u, 16u, 16u>;
    template struct detail::amdgcn_mfma<bfloat16_t, bfloat16_t, bfloat16_t, 32u, 32u, 8u>;
#endif // ROCWMMA_ARCH_GFX90A || ROCWMMA_ARCH_GFX942 || ROCWMMA_ARCH_GFX950

    // The public alias names the same specialization.
    static_assert(is_same_v<Mfma_impl<float16_t, float16_t, float16_t, 16u, 16u, 16u>,
                            detail::amdgcn_mfma<float16_t, float16_t, float16_t, 16u, 16u, 16u>>);
} // namespace rocwmma
#endif // ROCWMMA_ARCH_GFX9
