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

// Magic numbers of 32-bit unsigned division, which the kernels of the kernel-pack backends and of
// the KE backend use to split element indices into coordinates.

#ifndef HIPTENSOR_BACKENDS_KPACK_MAGIC_HPP
#define HIPTENSOR_BACKENDS_KPACK_MAGIC_HPP

#include <cstdint>
#include <utility>

namespace hiptensor
{
    namespace kpack
    {
        // floor(x / d) == umulhi(x, m) >> s for 0 <= x < 2^31; (0, 0) for d == 1 (the kernels
        // then use x itself). Matches hiptensor_aot.common.magic_u31.
        inline std::pair<uint32_t, uint32_t> magicU31(uint32_t d)
        {
            if(d <= 1u)
            {
                return {0u, 0u};
            }
            constexpr uint64_t limit = uint64_t(1) << 31;
            for(uint32_t s = 32; s < 64; s++)
            {
                // m = ceil(2^s / d), exact in 128-bit arithmetic
                unsigned __int128 p = static_cast<unsigned __int128>(1) << s;
                unsigned __int128 m = (p + d - 1) / d;
                if(m >= (static_cast<unsigned __int128>(1) << 32))
                {
                    break;
                }
                unsigned __int128 e = m * d - p;
                if(e * (limit - 1) < p)
                {
                    return {static_cast<uint32_t>(m), s - 32};
                }
            }
            return {0u, 0u}; // unreachable for 1 < d < 2^31
        }
    } // namespace kpack
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KPACK_MAGIC_HPP
