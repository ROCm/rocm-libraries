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

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "data_types.hpp"
#include "hash.hpp"

namespace hiptensor
{
    namespace detail
    {
        // Appends the size of the values, then the values, so that the boundary between two
        // vectors is part of the key.
        template <typename T>
        void appendSized(std::vector<std::size_t>& out, std::vector<T> const& values)
        {
            out.push_back(values.size());
            for(auto value : values)
            {
                out.push_back(static_cast<std::size_t>(value));
            }
        }

        inline void appendOperand(std::vector<std::size_t>&   out,
                                  hiptensorTensorDescriptor_t desc,
                                  std::vector<int32_t> const& modes)
        {
            out.push_back(desc != nullptr);
            if(desc != nullptr)
            {
                out.push_back(static_cast<std::size_t>(desc->mType));
                out.push_back(desc->mAlignmentRequirement);
                appendSized(out, desc->mLengths);
                appendSized(out, desc->mStrides);
            }
            appendSized(out, modes);
        }

        // The splitmix64 finalizer: a bijection of 64-bit values in which every input bit
        // affects every output bit.
        inline uint64_t mix64(uint64_t x)
        {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        }
    } // namespace detail

    // The plan cache key of a problem, for the solutions of the backend whose cache name is
    // given: the cache name, the tag, the operation type, the contraction kind, the compute and
    // scalar types, the operators, and the data type, alignment, lengths, strides and modes of
    // each of A to E. Each operand's rank is part of the key, so problems that only differ in
    // how their dimensions are split between operands get different keys. Every operator is part
    // of the key, given its operand or not, as kernel selection reads them all.
    // The fields are mixed one by one with mix64 rather than combined with Hash, whose
    // combination of the integers themselves maps many problems with small extents and strides
    // to the same value. The key is the same on every platform.
    inline std::size_t planCacheKey(hiptensorOperationDescriptor_t desc,
                                    std::string const&             cacheName)
    {
        std::vector<std::size_t> fields{desc->mTag,
                                        static_cast<std::size_t>(desc->mOperationType),
                                        static_cast<std::size_t>(desc->mContractionOpId),
                                        static_cast<std::size_t>(desc->mDescCompute),
                                        static_cast<std::size_t>(desc->mScalarType),
                                        static_cast<std::size_t>(desc->mOpAC),
                                        static_cast<std::size_t>(desc->mOpABC)};
        for(auto op : {desc->mOpA, desc->mOpB, desc->mOpC, desc->mOpD})
        {
            fields.push_back(static_cast<std::size_t>(op));
        }
        detail::appendOperand(fields, desc->mDescA, desc->mModeA);
        detail::appendOperand(fields, desc->mDescB, desc->mModeB);
        detail::appendOperand(fields, desc->mDescC, desc->mModeC);
        detail::appendOperand(fields, desc->mDescD, desc->mModeD);
        detail::appendOperand(fields, desc->mDescE, desc->mModeE);

        uint64_t key = detail::mix64(Hash{}(cacheName));
        for(auto field : fields)
        {
            key = detail::mix64(key ^ static_cast<uint64_t>(field));
        }
        return static_cast<std::size_t>(key);
    }
} // namespace hiptensor
