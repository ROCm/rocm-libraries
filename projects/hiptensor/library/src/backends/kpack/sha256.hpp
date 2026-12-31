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

// SHA-256 for the kernel cache (kpack/kernel_cache.hpp): entry identities and file integrity.

#ifndef HIPTENSOR_BACKENDS_KPACK_SHA256_HPP
#define HIPTENSOR_BACKENDS_KPACK_SHA256_HPP

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace hiptensor
{
    namespace kpack
    {
        namespace digest
        {
            class Sha256
            {
            public:
                Sha256();
                void                    update(void const* data, size_t size);
                std::array<uint8_t, 32> digest();

            private:
                void                    block(uint8_t const* p);
                std::array<uint32_t, 8> mH;
                std::array<uint8_t, 64> mBuf{};
                size_t                  mBufLen = 0;
                uint64_t                mBits   = 0;
            };

            std::array<uint8_t, 32> sha256Of(void const* data, size_t size);

            // Lower-case hexadecimal digits of `size` bytes.
            std::string hexOf(uint8_t const* data, size_t size);
        } // namespace digest
    } // namespace kpack
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KPACK_SHA256_HPP
