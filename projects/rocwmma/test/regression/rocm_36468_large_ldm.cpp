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

// Regression test for ROCM-36468
//
// Bug: load_matrix_sync and store_matrix_sync computed the element offset
//      row * ldm + col in 32 bits. Once the offset reached 2^32, it wrapped:
//      loads read the wrong element and stores wrote to the wrapped address,
//      corrupting memory outside the tile. For example, with ldm = 2^29 a
//      16-row tile wraps row 8 onto row 0 and row 15 onto row 7.
// Fix: Element offsets are computed in 64 bits. ldm stays uint32_t.
//
// The tiles are int8 to keep the allocations at about 4.5 GB or less. Each case
// skips if the device does not have enough free memory. The cases are named
// LargeLdm*: the regression_tests CTest entry filters them out, so they do not
// run in the quick tier, and regression_large_ldm runs them (see CMakeLists.txt).

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>

#include <cstdint>
#include <ostream>
#include <sstream>
#include <string>
#include <vector>

#include "hip_device.hpp"

namespace
{
    using namespace rocwmma;

    constexpr uint32_t BlockK   = 16u;
    constexpr int8_t   Sentinel = int8_t(-100);

    template <uint32_t BlockM>
    constexpr bool isBlockMSupported()
    {
        return BlockM == 16u ? (bool)ROCWMMA_BLOCK_DIM_16_SUPPORTED
                             : (bool)ROCWMMA_BLOCK_DIM_32_SUPPORTED;
    }

    // Leading dimension of the compact copy of the tile
    template <uint32_t BlockM, typename Layout>
    constexpr uint32_t compactLd()
    {
        return is_same_v<Layout, row_major> ? BlockK : BlockM;
    }

    // Load the tile from the buffer with the large ldm and store it to a compact buffer.
    template <uint32_t BlockM, typename Layout>
    __global__ void loadLargeLdm(int8_t const* large, uint32_t ldm, int8_t* compact)
    {
        if constexpr(isBlockMSupported<BlockM>())
        {
            fragment<matrix_a, BlockM, 16, BlockK, int8_t, Layout> frag;
            load_matrix_sync(frag, large, ldm);
            store_matrix_sync(compact, frag, compactLd<BlockM, Layout>());
        }
    }

    // Load the tile from a compact buffer and store it to the buffer with the large ldm.
    template <uint32_t BlockM, typename Layout>
    __global__ void storeLargeLdm(int8_t* large, uint32_t ldm, int8_t const* compact)
    {
        if constexpr(isBlockMSupported<BlockM>())
        {
            fragment<matrix_a, BlockM, 16, BlockK, int8_t, Layout> frag;
            load_matrix_sync(frag, compact, compactLd<BlockM, Layout>());
            store_matrix_sync(large, frag, ldm);
        }
    }

    __global__ void blockMSupported(int32_t* result)
    {
        if(threadIdx.x == 0u)
        {
            result[0] = ROCWMMA_BLOCK_DIM_16_SUPPORTED;
            result[1] = ROCWMMA_BLOCK_DIM_32_SUPPORTED;
        }
    }

    struct LargeLdmCase
    {
        std::string name;
        uint32_t    blockM;
        bool        rowMajor;
        uint32_t    ldm;
        void (*load)(int8_t const*, uint32_t, int8_t*);
        void (*store)(int8_t*, uint32_t, int8_t const*);

        // The tile has majorCount runs of minorCount contiguous elements, ldm apart.
        uint32_t majorCount() const
        {
            return rowMajor ? blockM : BlockK;
        }
        uint32_t minorCount() const
        {
            return rowMajor ? BlockK : blockM;
        }

        // Element offset of (row, col) in the buffer with the large ldm
        uint64_t offset(uint32_t row, uint32_t col) const
        {
            return rowMajor ? uint64_t(row) * ldm + col : uint64_t(col) * ldm + row;
        }

        // Element index of (row, col) in the compact buffer
        uint32_t compactIndex(uint32_t row, uint32_t col) const
        {
            return rowMajor ? row * BlockK + col : col * blockM + row;
        }

        uint64_t bytes() const
        {
            return uint64_t(majorCount() - 1u) * ldm + minorCount();
        }

        // Whether the element offset belongs to the tile
        bool inTile(uint64_t off) const
        {
            return off / ldm < majorCount() && off % ldm < minorCount();
        }
    };

    void PrintTo(LargeLdmCase const& c, std::ostream* os)
    {
        *os << c.name;
    }

    template <uint32_t BlockM, typename Layout>
    LargeLdmCase makeCase(std::string name, uint32_t ldm)
    {
        return {std::move(name),
                BlockM,
                is_same_v<Layout, row_major>,
                ldm,
                loadLargeLdm<BlockM, Layout>,
                storeLargeLdm<BlockM, Layout>};
    }

    int8_t value(uint32_t row, uint32_t col)
    {
        // 1..125, never the sentinel
        return int8_t(1u + (row * BlockK + col) % 125u);
    }

    std::string where(LargeLdmCase const& c, uint32_t row, uint32_t col)
    {
        std::ostringstream ss;
        ss << "row=" << row << ", col=" << col << ", offset=" << c.offset(row, col);
        return ss.str();
    }

    class LargeLdm : public ::testing::TestWithParam<LargeLdmCase>
    {
    };

    TEST_P(LargeLdm, LoadAndStore)
    {
        auto& c      = GetParam();
        auto& device = HipDevice::instance();
        if(device->getGcnArch() == HipDevice::UNSUPPORTED_ARCH)
        {
            GTEST_SKIP() << "unsupported host device";
        }

        int32_t* supported = nullptr;
        ASSERT_EQ(hipMalloc(&supported, 2 * sizeof(int32_t)), hipSuccess);
        hipLaunchKernelGGL(blockMSupported, dim3(1), dim3(device->warpSize()), 0, 0, supported);
        int32_t hostSupported[2] = {};
        ASSERT_EQ(hipMemcpy(hostSupported, supported, sizeof(hostSupported), hipMemcpyDeviceToHost),
                  hipSuccess);
        ASSERT_EQ(hipFree(supported), hipSuccess);
        if(!hostSupported[c.blockM == 16u ? 0 : 1])
        {
            GTEST_SKIP() << "BlockM " << c.blockM << " is not supported on this device";
        }

        // Leave headroom for the runtime and other allocations
        size_t const headroom   = size_t(256) << 20;
        size_t       freeBytes  = 0;
        size_t       totalBytes = 0;
        ASSERT_EQ(hipMemGetInfo(&freeBytes, &totalBytes), hipSuccess);
        if(freeBytes < c.bytes() + headroom)
        {
            GTEST_SKIP() << "needs " << ((c.bytes() + headroom) >> 20) << " MiB of free memory, "
                         << (freeBytes >> 20) << " MiB available";
        }

        int8_t* large = nullptr;
        auto    err   = hipMalloc(&large, c.bytes());
        if(err == hipErrorOutOfMemory)
        {
            (void)hipGetLastError();
            GTEST_SKIP() << "could not allocate " << (c.bytes() >> 20) << " MiB";
        }
        ASSERT_EQ(err, hipSuccess);

        uint32_t const      tileSize = c.blockM * BlockK;
        int8_t*             compact  = nullptr;
        std::vector<int8_t> hostCompact(tileSize);
        std::vector<int8_t> run(c.minorCount());
        ASSERT_EQ(hipMalloc(&compact, tileSize), hipSuccess);

        // The element (row, col) of a run
        auto runElement = [&](uint32_t major, uint32_t minor) {
            return c.rowMajor ? std::make_pair(major, minor) : std::make_pair(minor, major);
        };

        // Load: write the tile with the large ldm, then load it.
        ASSERT_EQ(hipMemset(large, Sentinel, c.bytes()), hipSuccess);
        for(uint32_t major = 0; major < c.majorCount(); ++major)
        {
            for(uint32_t minor = 0; minor < c.minorCount(); ++minor)
            {
                auto rc    = runElement(major, minor);
                run[minor] = value(rc.first, rc.second);
            }
            ASSERT_EQ(
                hipMemcpy(
                    large + uint64_t(major) * c.ldm, run.data(), run.size(), hipMemcpyHostToDevice),
                hipSuccess);
        }
        ASSERT_EQ(hipMemset(compact, 0, tileSize), hipSuccess);
        hipLaunchKernelGGL(c.load, dim3(1), dim3(device->warpSize()), 0, 0, large, c.ldm, compact);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(hipMemcpy(hostCompact.data(), compact, tileSize, hipMemcpyDeviceToHost),
                  hipSuccess);

        uint32_t loadErrors = 0u;
        for(uint32_t row = 0; row < c.blockM; ++row)
        {
            for(uint32_t col = 0; col < BlockK; ++col)
            {
                auto got = hostCompact[c.compactIndex(row, col)];
                if(got != value(row, col) && ++loadErrors <= 8u)
                {
                    ADD_FAILURE() << "load: " << where(c, row, col) << ": got " << int(got)
                                  << ", expected " << int(value(row, col));
                }
            }
        }
        EXPECT_EQ(loadErrors, 0u) << "elements loaded incorrectly";

        // Store: store the tile with the large ldm, then read back the tile and
        // the wrapped address of each element at or beyond 2^32.
        ASSERT_EQ(hipMemset(large, Sentinel, c.bytes()), hipSuccess);
        for(uint32_t row = 0; row < c.blockM; ++row)
        {
            for(uint32_t col = 0; col < BlockK; ++col)
            {
                hostCompact[c.compactIndex(row, col)] = value(row, col);
            }
        }
        ASSERT_EQ(hipMemcpy(compact, hostCompact.data(), tileSize, hipMemcpyHostToDevice),
                  hipSuccess);
        hipLaunchKernelGGL(c.store, dim3(1), dim3(device->warpSize()), 0, 0, large, c.ldm, compact);
        ASSERT_EQ(hipGetLastError(), hipSuccess);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        uint32_t storeErrors   = 0u;
        uint32_t wrappedWrites = 0u;
        for(uint32_t major = 0; major < c.majorCount(); ++major)
        {
            ASSERT_EQ(
                hipMemcpy(
                    run.data(), large + uint64_t(major) * c.ldm, run.size(), hipMemcpyDeviceToHost),
                hipSuccess);
            for(uint32_t minor = 0; minor < c.minorCount(); ++minor)
            {
                auto rc = runElement(major, minor);
                if(run[minor] != value(rc.first, rc.second) && ++storeErrors <= 8u)
                {
                    ADD_FAILURE() << "store: " << where(c, rc.first, rc.second) << ": got "
                                  << int(run[minor]) << ", expected "
                                  << int(value(rc.first, rc.second));
                }

                // A 32-bit offset would wrap to this address. Unless it is part of the
                // tile, the store must not have changed it.
                uint64_t off     = c.offset(rc.first, rc.second);
                uint64_t wrapped = off & 0xFFFFFFFFull;
                if(off != wrapped && !c.inTile(wrapped))
                {
                    int8_t got = 0;
                    ASSERT_EQ(hipMemcpy(&got, large + wrapped, 1, hipMemcpyDeviceToHost),
                              hipSuccess);
                    if(got != Sentinel && ++wrappedWrites <= 8u)
                    {
                        ADD_FAILURE() << "store: " << where(c, rc.first, rc.second)
                                      << " also wrote the wrapped offset " << wrapped;
                    }
                }
            }
        }
        EXPECT_EQ(storeErrors, 0u) << "elements stored incorrectly";
        EXPECT_EQ(wrappedWrites, 0u) << "stores to wrapped 32-bit offsets";

        EXPECT_EQ(hipFree(compact), hipSuccess);
        EXPECT_EQ(hipFree(large), hipSuccess);
    }

    // Each ldm is a multiple of 16 bytes, the widest access of rocWMMA, so that the
    // vector loads and stores of every tile are aligned.
    std::vector<LargeLdmCase> largeLdmCases()
    {
        return {
            // The reported ldm, 300000001, rounded to 16 bytes: row 15 at offset 4500000000
            makeCase<16u, row_major>("Rows16RowMajorLdm300000000", 300000000u),
            makeCase<16u, col_major>("Rows16ColMajorLdm300000000", 300000000u),
            // Offsets between 2^31 and 2^32: no wrap in unsigned 32-bit math, but a
            // signed 32-bit offset would be negative
            makeCase<16u, row_major>("Rows16RowMajorLdm200000000", 200000000u),
            // The reported 32x16 case, rounded to 16 bytes: 31 * ldm = 2^32 + 368
            makeCase<32u, row_major>("Rows32RowMajorLdm138547344", 138547344u),
            makeCase<32u, col_major>("Rows32ColMajorLdm300000000", 300000000u),
            // 15 * ldm = 2^32 - 16: column 15 crosses 2^32 at row 16, so only rows
            // 16..31 of the column wrap
            makeCase<32u, col_major>("Rows32ColMajorLdm286331152", 286331152u),
        };
    }

    INSTANTIATE_TEST_SUITE_P(Rocm36468,
                             LargeLdm,
                             ::testing::ValuesIn(largeLdmCases()),
                             [](auto const& info) { return info.param.name; });

} // namespace
