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

// hiptensorReduce with C != D: the reduction kernels update D in place, so C is first copied to
// D. The copy must cover every element of C and D (which share their strides) and write nothing
// between the elements of a padded or strided D. Each case runs a sum reduction into such a D, for
// each data type the reductions serve (FP16, BF16, FP32 and FP64: elements of 2, 4 and 8 bytes),
// and checks every element of D's buffer: the results, and the sentinel left in the gaps.

#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include <gtest/gtest.h>

#include <cstdint>
#include <type_traits>
#include <vector>

#include "api_test_helpers.hpp"

namespace
{
    // All values are small integers (below 256, exact in every data type), alpha and beta are 1
    // and the reduction is a sum, so every result is exact and is compared bit for bit.
    constexpr float kDSentinel = -1.0f;
    constexpr float kCGapValue = -7.0f;

    struct StreamGuard
    {
        hipStream_t stream = nullptr;
        StreamGuard()
        {
            CHECK_HIP_ERROR(hipStreamCreate(&stream));
        }
        ~StreamGuard()
        {
            if(stream)
            {
                static_cast<void>(hipStreamDestroy(stream));
            }
        }
        StreamGuard(StreamGuard const&)            = delete;
        StreamGuard& operator=(StreamGuard const&) = delete;
    };

    int64_t elementSpan(std::vector<int64_t> const& lens, std::vector<int64_t> const& strides)
    {
        int64_t span = 1;
        for(size_t d = 0; d < lens.size(); d++)
        {
            span += (lens[d] - 1) * strides[d];
        }
        return span;
    }

    // The data and compute types of a reduction of T.
    template <typename T>
    struct ReductionTypes;
    template <>
    struct ReductionTypes<_Float16>
    {
        static constexpr hiptensorDataType_t          data    = HIPTENSOR_R_16F;
        static constexpr hiptensorComputeDescriptor_t compute = HIPTENSOR_COMPUTE_DESC_32F;
    };
    template <>
    struct ReductionTypes<hip_bfloat16>
    {
        static constexpr hiptensorDataType_t          data    = HIPTENSOR_R_16BF;
        static constexpr hiptensorComputeDescriptor_t compute = HIPTENSOR_COMPUTE_DESC_32F;
    };
    template <>
    struct ReductionTypes<float>
    {
        static constexpr hiptensorDataType_t          data    = HIPTENSOR_R_32F;
        static constexpr hiptensorComputeDescriptor_t compute = HIPTENSOR_COMPUTE_DESC_32F;
    };
    template <>
    struct ReductionTypes<double>
    {
        static constexpr hiptensorDataType_t          data    = HIPTENSOR_R_64F;
        static constexpr hiptensorComputeDescriptor_t compute = HIPTENSOR_COMPUTE_DESC_64F;
    };

    template <typename T>
    std::vector<T> toType(std::vector<float> const& values)
    {
        std::vector<T> result;
        result.reserve(values.size());
        for(auto value : values)
        {
            result.push_back(static_cast<T>(value));
        }
        return result;
    }

    // Reduces a packed A (modes modeA, extents lensA) of T to C and D (modes modeD, strides
    // stridesD) and checks D's whole buffer against a loop reference.
    template <typename T>
    void runReduction(std::vector<int64_t> const& lensA,
                      std::vector<int32_t> const& modeA,
                      std::vector<int32_t> const& modeD,
                      std::vector<int64_t> const& stridesD)
    {
        // The reduction kernels the expectations describe are the Composable Kernel ones.
        hiptensor_test::ScopedBackend backend("ck");

        // Position in A of each mode of D, and D's extents.
        std::vector<size_t>  posInA;
        std::vector<int64_t> lensD;
        for(auto mode : modeD)
        {
            for(size_t a = 0; a < modeA.size(); a++)
            {
                if(modeA[a] == mode)
                {
                    posInA.push_back(a);
                    lensD.push_back(lensA[a]);
                }
            }
        }
        ASSERT_EQ(lensD.size(), modeD.size());

        auto const countA = hiptensor_test::elementCount(lensA);
        auto const countD = hiptensor_test::elementCount(lensD);
        auto const spanD  = elementSpan(lensD, stridesD);

        // A holds small integers; C holds 100 + i at the offset of D's i-th element (first mode
        // fastest) and kCGapValue between the elements; D starts as kDSentinel everywhere.
        std::vector<float> hostA(countA);
        for(int64_t i = 0; i < countA; i++)
        {
            hostA[i] = static_cast<float>(i % 17 + 1);
        }
        std::vector<float> hostC(spanD, kCGapValue);
        std::vector<float> expected(spanD, kDSentinel);
        for(int64_t i = 0; i < countD; i++)
        {
            int64_t rest = i, offset = 0;
            for(size_t d = 0; d < lensD.size(); d++)
            {
                offset += (rest % lensD[d]) * stridesD[d];
                rest /= lensD[d];
            }
            hostC[offset]    = static_cast<float>(100 + i);
            expected[offset] = hostC[offset];
        }

        // expected = C + sum over the reduced modes of A, at D's offsets.
        auto const stridesA = hiptensor_test::packedStrides(lensA);
        for(int64_t i = 0; i < countA; i++)
        {
            int64_t              rest = i, offsetD = 0;
            std::vector<int64_t> coord(lensA.size());
            for(size_t a = 0; a < lensA.size(); a++)
            {
                coord[a] = rest % lensA[a];
                rest /= lensA[a];
            }
            for(size_t d = 0; d < modeD.size(); d++)
            {
                offsetD += coord[posInA[d]] * stridesD[d];
            }
            expected[offsetD] += hostA[i];
        }

        hiptensor_test::ApiObjects api;
        auto                       descA = api.tensor(lensA, stridesA, ReductionTypes<T>::data);
        auto                       descD = api.tensor(lensD, stridesD, ReductionTypes<T>::data);

        hiptensorOperationDescriptor_t op = nullptr;
        ASSERT_EQ(hiptensorCreateReduction(api.handle,
                                           &op,
                                           descA,
                                           modeA.data(),
                                           HIPTENSOR_OP_IDENTITY,
                                           descD,
                                           modeD.data(),
                                           HIPTENSOR_OP_IDENTITY,
                                           descD,
                                           modeD.data(),
                                           HIPTENSOR_OP_ADD,
                                           ReductionTypes<T>::compute),
                  HIPTENSOR_STATUS_SUCCESS);
        api.keep(op);

        hiptensorPlan_t plan   = nullptr;
        auto            status = api.plan(op, plan);
        // Only a device the library doesn't serve is skipped; any other status, NOT_SUPPORTED
        // included, means the library refused a reduction it must accept. (The status name is
        // not printed: CTest takes the name of ARCH_MISMATCH as a skip of the whole binary.)
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "The device has no reduction kernels for this data type";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

        hiptensor_test::DeviceBuffer<T> devA(toType<T>(hostA));
        hiptensor_test::DeviceBuffer<T> devC(toType<T>(hostC));
        hiptensor_test::DeviceBuffer<T> devD(toType<T>(std::vector<float>(spanD, kDSentinel)));

        StreamGuard stream;
        // The scalars have the compute type: f32, or f64 for f64 data.
        using Scalar       = std::conditional_t<std::is_same_v<T, double>, double, float>;
        Scalar const alpha = 1;
        Scalar const beta  = 1;
        ASSERT_EQ(hiptensorReduce(api.handle,
                                  plan,
                                  &alpha,
                                  devA.ptr,
                                  &beta,
                                  devC.ptr,
                                  devD.ptr,
                                  nullptr,
                                  0,
                                  stream.stream),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hipStreamSynchronize(stream.stream), hipSuccess);

        auto const result = devD.read();
        for(int64_t i = 0; i < spanD; i++)
        {
            EXPECT_EQ(static_cast<float>(result[i]), expected[i]) << "at offset " << i << " of D";
        }
    }

    template <typename T>
    class ReductionOutputCopyTest : public ::testing::Test
    {
    };
    // The _Float16 ABI for ppc64le is not yet finalized: amd-clang has added
    // support for the type, but GCC has not, so the GCC-built libstdc++ runtime
    // provides no RTTI (typeinfo) for _Float16. gtest names typed suites via
    // typeid(T).name(), so including it here fails to link. Drop FP16 on ppc64le.
    // Tracked by ROCm/TheRock#11015: re-enable once the ABI is finalized
    // and libstdc++ ships the typeinfo. amd-clang has provisional support
    // (ROCm/llvm-project#3810).
#if defined(__powerpc64__) || defined(__PPC64__)
    using ReductionDataTypes = ::testing::Types<hip_bfloat16, float, double>;
#else
    using ReductionDataTypes = ::testing::Types<_Float16, hip_bfloat16, float, double>;
#endif
} // namespace

TYPED_TEST_SUITE(ReductionOutputCopyTest, ReductionDataTypes);

// Rank-1 output with stride 2: D's elements are at the even offsets.
TYPED_TEST(ReductionOutputCopyTest, StridedRank1Output)
{
    runReduction<TypeParam>({4, 3}, {'m', 'k'}, {'m'}, {2});
}

// Rank-2 output whose second mode is padded (leading dimension 5 for an extent of 3).
TYPED_TEST(ReductionOutputCopyTest, PaddedRank2Output)
{
    runReduction<TypeParam>({3, 2, 4}, {'m', 'k', 'n'}, {'m', 'n'}, {1, 5});
}

// Rank-2 output with its modes in the other order than A's, and padded.
TYPED_TEST(ReductionOutputCopyTest, PaddedPermutedRank2Output)
{
    runReduction<TypeParam>({3, 2, 4}, {'m', 'k', 'n'}, {'n', 'm'}, {6, 1});
}

// Packed output with its modes in the other order than A's: contiguous, copied in one piece.
TYPED_TEST(ReductionOutputCopyTest, PackedPermutedRank2Output)
{
    runReduction<TypeParam>({3, 2, 4}, {'m', 'k', 'n'}, {'n', 'm'}, {3, 1});
}
