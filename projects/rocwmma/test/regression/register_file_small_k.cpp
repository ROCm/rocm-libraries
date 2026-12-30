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
// to_register_file views a fragment as a [RegCount x WaveSize] matrix_b fragment.
// With fewer than four elements per thread, e.g., float64 16x16x4 or xfloat32 16x16x8 on
// wave64, or with three elements per thread, e.g., float32 48x16x4 on wave64, the register
// file fragment had no valid layout and failed to compile.
// The register file fragment is stored and loaded, then transformed back. The result
// must match the input, and the stored register file must hold every input element once.
// If the fragment is padded, the register file also holds its padding, which is zero.
#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>
#include <rocwmma/rocwmma_transforms.hpp>

#include <algorithm>
#include <cstring>
#include <vector>

#include "hip_device.hpp"

namespace
{
    using namespace rocwmma;

    // WaveSize is the wave size that the case needs, or 0 for any wave size.
    // Writes the element count of the stored register file, [RegCount x WaveSize].
    // It can be larger than the input if the fragment is padded.
    template <uint32_t WaveSize,
              typename MatrixT,
              uint32_t BlockM,
              uint32_t BlockN,
              uint32_t BlockK,
              typename DataT,
              typename DataLayoutT>
    __global__ void registerFileSize(uint32_t* rfSize)
    {
#if ROCWMMA_BLOCK_DIM_16_SUPPORTED
        if constexpr(WaveSize == 0u || WaveSize == Constants::AMDGCN_WAVE_SIZE)
        {
            using FragT         = fragment<MatrixT, BlockM, BlockN, BlockK, DataT, DataLayoutT>;
            using RegisterFileT = decay_t<decltype(to_register_file(FragT{}))>;
            *rfSize             = RegisterFileT::size() * Constants::AMDGCN_WAVE_SIZE;
        }
#endif
    }

    // WaveSize is the wave size that the case needs, or 0 for any wave size.
    // RfLayoutT is the data layout of the stored register file.
    template <uint32_t WaveSize,
              typename MatrixT,
              uint32_t BlockM,
              uint32_t BlockN,
              uint32_t BlockK,
              typename DataT,
              typename DataLayoutT,
              typename RfLayoutT>
    __global__ void registerFileRoundTrip(DataT const* in, DataT* rf, DataT* out, uint32_t ld)
    {
#if ROCWMMA_BLOCK_DIM_16_SUPPORTED
        if constexpr(WaveSize == 0u || WaveSize == Constants::AMDGCN_WAVE_SIZE)
        {
            using FragT = fragment<MatrixT, BlockM, BlockN, BlockK, DataT, DataLayoutT>;

            FragT frag;
            load_matrix_sync(frag, in, ld);
            auto registerFile   = apply_data_layout<RfLayoutT>(to_register_file(frag));
            using RegisterFileT = decay_t<decltype(registerFile)>;

            // The register file is [RegCount x WaveSize]
            constexpr uint32_t RegCount = RegisterFileT::size();
            constexpr uint32_t ldRf
                = is_same_v<RfLayoutT, row_major> ? Constants::AMDGCN_WAVE_SIZE : RegCount;
            store_matrix_sync(rf, registerFile, ldRf);

            RegisterFileT loaded;
            load_matrix_sync(loaded, rf, ldRf);
            store_matrix_sync(
                out, from_register_file<FragT>(apply_data_layout<DataLayoutT>(loaded)), ld);
        }
#endif
    }

    template <uint32_t WaveSize,
              typename MatrixT,
              uint32_t BlockM,
              uint32_t BlockN,
              uint32_t BlockK,
              typename DataT,
              typename DataLayoutT,
              typename RfLayoutT>
    void runRegisterFileRoundTrip()
    {
        // HipDevice exits the process if there is no device, so check first.
        int count = 0;
        if(hipGetDeviceCount(&count) != hipSuccess || count == 0)
            GTEST_SKIP() << "no ROCm-capable device";
        auto& device = HipDevice::instance();
        if(device->getGcnArch() == HipDevice::UNSUPPORTED_ARCH)
            GTEST_SKIP() << "unsupported host device";
        if(WaveSize != 0u && device->warpSize() != WaveSize)
            GTEST_SKIP() << "the case needs wave size " << WaveSize;

        // matrix_a is BlockM x BlockK, matrix_b is BlockK x BlockN
        constexpr bool     isA  = is_same_v<MatrixT, matrix_a>;
        constexpr uint32_t rows = isA ? BlockM : BlockK;
        constexpr uint32_t cols = isA ? BlockK : BlockN;
        constexpr uint32_t ld   = is_same_v<DataLayoutT, row_major> ? cols : rows;
        constexpr uint32_t size = rows * cols;

        // The register file holds the padded fragment, so it can be larger than the input.
        // Its size depends on the wave size, so the device reports it.
        uint32_t* devRfSize = nullptr;
        ASSERT_EQ(hipMalloc(&devRfSize, sizeof(uint32_t)), hipSuccess);
        ASSERT_EQ(hipMemset(devRfSize, 0, sizeof(uint32_t)), hipSuccess);
        hipLaunchKernelGGL(
            (registerFileSize<WaveSize, MatrixT, BlockM, BlockN, BlockK, DataT, DataLayoutT>),
            dim3(1),
            dim3(1),
            0,
            0,
            devRfSize);
        EXPECT_EQ(hipGetLastError(), hipSuccess);
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
        uint32_t rfSize = 0u;
        ASSERT_EQ(hipMemcpy(&rfSize, devRfSize, sizeof(uint32_t), hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_EQ(hipFree(devRfSize), hipSuccess);
        ASSERT_GE(rfSize, size);

        // Distinct small integers are exact in every tested type. The register file starts
        // as -1, which must all be overwritten.
        std::vector<DataT> hostIn(size);
        std::vector<DataT> hostRf(rfSize, static_cast<DataT>(-1.0f));
        std::vector<DataT> hostOut(size);
        for(uint32_t i = 0; i < size; ++i)
        {
            hostIn[i]  = static_cast<DataT>(static_cast<float32_t>(i + 1u));
            hostOut[i] = static_cast<DataT>(0.0f);
        }

        DataT* devIn  = nullptr;
        DataT* devRf  = nullptr;
        DataT* devOut = nullptr;
        ASSERT_EQ(hipMalloc(&devIn, size * sizeof(DataT)), hipSuccess);
        ASSERT_EQ(hipMalloc(&devRf, rfSize * sizeof(DataT)), hipSuccess);
        ASSERT_EQ(hipMalloc(&devOut, size * sizeof(DataT)), hipSuccess);
        ASSERT_EQ(hipMemcpy(devIn, hostIn.data(), size * sizeof(DataT), hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(devRf, hostRf.data(), rfSize * sizeof(DataT), hipMemcpyHostToDevice),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(devOut, hostOut.data(), size * sizeof(DataT), hipMemcpyHostToDevice),
                  hipSuccess);

        hipLaunchKernelGGL((registerFileRoundTrip<WaveSize,
                                                  MatrixT,
                                                  BlockM,
                                                  BlockN,
                                                  BlockK,
                                                  DataT,
                                                  DataLayoutT,
                                                  RfLayoutT>),
                           dim3(1),
                           dim3(device->warpSize()),
                           0,
                           0,
                           devIn,
                           devRf,
                           devOut,
                           ld);
        EXPECT_EQ(hipGetLastError(), hipSuccess);
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(hipMemcpy(hostRf.data(), devRf, rfSize * sizeof(DataT), hipMemcpyDeviceToHost),
                  hipSuccess);
        ASSERT_EQ(hipMemcpy(hostOut.data(), devOut, size * sizeof(DataT), hipMemcpyDeviceToHost),
                  hipSuccess);

        uint32_t errors = 0u;
        for(uint32_t i = 0; i < size; ++i)
        {
            if(std::memcmp(&hostOut[i], &hostIn[i], sizeof(DataT)) != 0 && errors++ < 8u)
                ADD_FAILURE() << "element " << i << ": " << static_cast<float32_t>(hostOut[i])
                              << " != " << static_cast<float32_t>(hostIn[i]);
        }
        EXPECT_EQ(errors, 0u);

        // The stored register file holds a permutation of the input, plus zero padding
        std::vector<float32_t> sortedRf(rfSize);
        for(uint32_t i = 0; i < rfSize; ++i)
            sortedRf[i] = static_cast<float32_t>(hostRf[i]);
        std::sort(sortedRf.begin(), sortedRf.end());
        uint32_t const padding  = rfSize - size;
        uint32_t       rfErrors = 0u;
        for(uint32_t i = 0; i < rfSize; ++i)
        {
            auto const expected = i < padding ? 0.0f : static_cast<float32_t>(i - padding + 1u);
            if(sortedRf[i] != expected && rfErrors++ < 8u)
                ADD_FAILURE() << "register file: sorted element " << i << ": " << sortedRf[i]
                              << " != " << expected;
        }
        EXPECT_EQ(rfErrors, 0u);

        EXPECT_EQ(hipFree(devIn), hipSuccess);
        EXPECT_EQ(hipFree(devRf), hipSuccess);
        EXPECT_EQ(hipFree(devOut), hipSuccess);
    }
}

#define REGISTER_FILE_TEST(MATRIX, BLOCK_M, BLOCK_N, BLOCK_K, DATA_T, LAYOUT)                      \
    TEST(RegisterFileSmallK, MATRIX##_##DATA_T##_##BLOCK_M##x##BLOCK_N##x##BLOCK_K##_##LAYOUT)     \
    {                                                                                              \
        runRegisterFileRoundTrip<0u, MATRIX, BLOCK_M, BLOCK_N, BLOCK_K, DATA_T, LAYOUT, LAYOUT>(); \
    }

// A case for one wave size, with the register file stored in RF_LAYOUT.
// It skips on devices with the other wave size.
#define REGISTER_FILE_TEST_WAVE(                                                                          \
    WAVE, MATRIX, BLOCK_M, BLOCK_N, BLOCK_K, DATA_T, LAYOUT, RF_LAYOUT)                                   \
    TEST(                                                                                                 \
        RegisterFileSmallK,                                                                               \
        wave##WAVE##_##MATRIX##_##DATA_T##_##BLOCK_M##x##BLOCK_N##x##BLOCK_K##_##LAYOUT##_rf_##RF_LAYOUT) \
    {                                                                                                     \
        runRegisterFileRoundTrip<WAVE,                                                                    \
                                 MATRIX,                                                                  \
                                 BLOCK_M,                                                                 \
                                 BLOCK_N,                                                                 \
                                 BLOCK_K,                                                                 \
                                 DATA_T,                                                                  \
                                 LAYOUT,                                                                  \
                                 RF_LAYOUT>();                                                            \
    }

// One or two elements per thread on wave64
REGISTER_FILE_TEST(matrix_a, 16, 16, 4, float64_t, row_major)
REGISTER_FILE_TEST(matrix_a, 16, 16, 4, float64_t, col_major)
REGISTER_FILE_TEST(matrix_b, 16, 16, 4, float64_t, row_major)
REGISTER_FILE_TEST(matrix_a, 16, 16, 8, xfloat32_t, row_major)
REGISTER_FILE_TEST(matrix_a, 16, 16, 8, xfloat32_t, col_major)
REGISTER_FILE_TEST(matrix_a, 16, 16, 4, float32_t, row_major)
REGISTER_FILE_TEST(matrix_b, 16, 16, 4, float32_t, col_major)
REGISTER_FILE_TEST(matrix_a, 16, 16, 8, float16_t, row_major)
REGISTER_FILE_TEST(matrix_a, 16, 16, 8, float16_t, col_major)

// Three elements per thread. rocWMMA can't load or store three consecutive elements per
// thread (the vector size must be a power of two), so these cases use data layouts in which
// the three elements of a thread are not consecutive in memory: row_major for the register
// file, and the given layout for the fragment.
REGISTER_FILE_TEST_WAVE(64, matrix_a, 48, 16, 4, float32_t, row_major, row_major)
REGISTER_FILE_TEST_WAVE(64, matrix_a, 48, 16, 4, float64_t, row_major, row_major)
REGISTER_FILE_TEST_WAVE(32, matrix_a, 16, 16, 6, float32_t, col_major, row_major)

// Control: four elements per thread on wave64 compiled before
REGISTER_FILE_TEST(matrix_a, 16, 16, 16, float32_t, row_major)
