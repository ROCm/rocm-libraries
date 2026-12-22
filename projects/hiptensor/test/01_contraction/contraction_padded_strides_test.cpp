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

// Contractions whose tensors have padded (non-packed) strides, planned with the selection
// algorithms that time every candidate kernel on scratch buffers during hiptensorCreatePlan.
// Covers real contractions and complex contractions, which decompose every tensor into
// packed real and imaginary buffers.

#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <ostream>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

namespace
{
    // Runs a cleanup function when the scope exits, including through a failed ASSERT_* or
    // GTEST_SKIP, which return from the test body early.
    template <typename F>
    struct ScopeExit
    {
        F mFn;
        ~ScopeExit()
        {
            mFn();
        }
    };
    template <typename F>
    ScopeExit(F) -> ScopeExit<F>;

    // Deliberately avoids printing the status name: CTest treats any output containing
    // the name of HIPTENSOR_STATUS_ARCH_MISMATCH as a skip of the whole binary.
    bool isSkipStatus(hiptensorStatus_t status)
    {
        return status == HIPTENSOR_STATUS_ARCH_MISMATCH || status == HIPTENSOR_STATUS_NOT_SUPPORTED;
    }

    std::string algoName(hiptensorAlgo_t algo)
    {
        return algo == HIPTENSOR_ALGO_DEFAULT_PATIENT ? "DefaultPatient" : "Default";
    }
} // namespace

class ContractionPaddedStridesTest : public ::testing::TestWithParam<hiptensorAlgo_t>
{
};

// D[m,n] = alpha * sum_k A[m,k] * B[n,k] + beta * C[m,n] in FP32, column-major (first mode
// fastest), with the second-mode stride of A, B, C and D padded far past the extent of the
// first mode. Each tensor then spans several MB, while its packed size is a few KB.
TEST_P(ContractionPaddedStridesTest, BilinearPaddedLeadingStrides)
{
    hiptensorAlgo_t const algo = GetParam();

    constexpr int64_t M   = 32;
    constexpr int64_t N   = 32;
    constexpr int64_t K   = 32;
    constexpr int64_t ldA = 64 * 1024; // packed: M
    constexpr int64_t ldB = 48 * 1024; // packed: N
    constexpr int64_t ldD = 40 * 1024; // packed: M; C and D share the layout

    // Elements spanned by each tensor: one past the offset of its last element.
    constexpr int64_t spanA = (M - 1) + (K - 1) * ldA + 1;
    constexpr int64_t spanB = (N - 1) + (K - 1) * ldB + 1;
    constexpr int64_t spanD = (M - 1) + (N - 1) * ldD + 1;

    // Values outside the tensors stay NaN, so a kernel that reads the padding is caught.
    float const        pad = std::nanf("");
    std::vector<float> hA(spanA, pad), hB(spanB, pad), hC(spanD, pad), hD(spanD, pad);
    for(int64_t k = 0; k < K; k++)
    {
        for(int64_t m = 0; m < M; m++)
        {
            hA[m + k * ldA] = static_cast<float>((m + 2 * k) % 7 - 3);
        }
        for(int64_t n = 0; n < N; n++)
        {
            hB[n + k * ldB] = static_cast<float>((3 * n + k) % 5 - 2);
        }
    }
    for(int64_t n = 0; n < N; n++)
    {
        for(int64_t m = 0; m < M; m++)
        {
            hC[m + n * ldD] = static_cast<float>((m + n) % 9 - 4);
        }
    }

    float const alpha = 1.5f;
    float const beta  = -0.5f;

    hiptensorHandle_t              handle = nullptr;
    hiptensorTensorDescriptor_t    descA = nullptr, descB = nullptr, descD = nullptr;
    hiptensorOperationDescriptor_t opDesc = nullptr;
    hiptensorPlanPreference_t      pref   = nullptr;
    hiptensorPlan_t                plan   = nullptr;
    void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr, *dWs = nullptr;

    ScopeExit cleanup{[&]() {
        (void)hipFree(dA);
        (void)hipFree(dB);
        (void)hipFree(dC);
        (void)hipFree(dD);
        (void)hipFree(dWs);
        if(plan)
            hiptensorDestroyPlan(plan);
        if(pref)
            hiptensorDestroyPlanPreference(pref);
        if(opDesc)
            hiptensorDestroyOperationDescriptor(opDesc);
        if(descA)
            hiptensorDestroyTensorDescriptor(descA);
        if(descB)
            hiptensorDestroyTensorDescriptor(descB);
        if(descD)
            hiptensorDestroyTensorDescriptor(descD);
        if(handle)
            hiptensorDestroy(handle);
    }};

    auto status = hiptensorCreate(&handle);
    if(isSkipStatus(status))
    {
        GTEST_SKIP() << "device not supported";
    }
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

    int64_t lensA[2]    = {M, K};
    int64_t stridesA[2] = {1, ldA};
    int64_t lensB[2]    = {N, K};
    int64_t stridesB[2] = {1, ldB};
    int64_t lensD[2]    = {M, N};
    int64_t stridesD[2] = {1, ldD};
    int32_t modeA[2]    = {'m', 'k'};
    int32_t modeB[2]    = {'n', 'k'};
    int32_t modeD[2]    = {'m', 'n'};

    ASSERT_EQ(
        hiptensorCreateTensorDescriptor(handle, &descA, 2, lensA, stridesA, HIPTENSOR_R_32F, 128),
        HIPTENSOR_STATUS_SUCCESS);
    ASSERT_EQ(
        hiptensorCreateTensorDescriptor(handle, &descB, 2, lensB, stridesB, HIPTENSOR_R_32F, 128),
        HIPTENSOR_STATUS_SUCCESS);
    ASSERT_EQ(
        hiptensorCreateTensorDescriptor(handle, &descD, 2, lensD, stridesD, HIPTENSOR_R_32F, 128),
        HIPTENSOR_STATUS_SUCCESS);

    status = hiptensorCreateContraction(handle,
                                        &opDesc,
                                        descA,
                                        modeA,
                                        HIPTENSOR_OP_IDENTITY,
                                        descB,
                                        modeB,
                                        HIPTENSOR_OP_IDENTITY,
                                        descD,
                                        modeD,
                                        HIPTENSOR_OP_IDENTITY,
                                        descD,
                                        modeD,
                                        HIPTENSOR_COMPUTE_DESC_32F);
    if(isSkipStatus(status))
    {
        GTEST_SKIP() << "contraction not supported on this device";
    }
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

    ASSERT_EQ(hiptensorCreatePlanPreference(handle, &pref, algo, HIPTENSOR_JIT_MODE_NONE),
              HIPTENSOR_STATUS_SUCCESS);

    uint64_t wsSize = 0;
    ASSERT_EQ(
        hiptensorEstimateWorkspaceSize(handle, opDesc, pref, HIPTENSOR_WORKSPACE_DEFAULT, &wsSize),
        HIPTENSOR_STATUS_SUCCESS);

    // Times every candidate kernel on scratch buffers, which must cover the padded tensors.
    status = hiptensorCreatePlan(handle, &plan, opDesc, pref, wsSize);
    if(isSkipStatus(status))
    {
        GTEST_SKIP() << "no contraction kernel for this problem on this device";
    }
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

    ASSERT_EQ(hipMalloc(&dA, sizeof(float) * spanA), hipSuccess);
    ASSERT_EQ(hipMalloc(&dB, sizeof(float) * spanB), hipSuccess);
    ASSERT_EQ(hipMalloc(&dC, sizeof(float) * spanD), hipSuccess);
    ASSERT_EQ(hipMalloc(&dD, sizeof(float) * spanD), hipSuccess);
    if(wsSize > 0)
    {
        ASSERT_EQ(hipMalloc(&dWs, wsSize), hipSuccess);
    }
    ASSERT_EQ(hipMemcpy(dA, hA.data(), sizeof(float) * spanA, hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(dB, hB.data(), sizeof(float) * spanB, hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(dC, hC.data(), sizeof(float) * spanD, hipMemcpyHostToDevice), hipSuccess);
    ASSERT_EQ(hipMemcpy(dD, hD.data(), sizeof(float) * spanD, hipMemcpyHostToDevice), hipSuccess);

    ASSERT_EQ(hiptensorContract(handle, plan, &alpha, dA, dB, &beta, dC, dD, dWs, wsSize, nullptr),
              HIPTENSOR_STATUS_SUCCESS);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_EQ(hipMemcpy(hD.data(), dD, sizeof(float) * spanD, hipMemcpyDeviceToHost), hipSuccess);

    // Inputs are small integers, so every partial sum is exact in FP32.
    int mismatches = 0;
    for(int64_t n = 0; n < N; n++)
    {
        for(int64_t m = 0; m < M; m++)
        {
            double acc = 0.0;
            for(int64_t k = 0; k < K; k++)
            {
                acc += double(hA[m + k * ldA]) * double(hB[n + k * ldB]);
            }
            double const expected = alpha * acc + beta * double(hC[m + n * ldD]);
            double const actual   = hD[m + n * ldD];
            if(!(std::abs(actual - expected) <= 1e-5 * (1.0 + std::abs(expected))))
            {
                if(mismatches++ < 10)
                {
                    ADD_FAILURE() << "D[" << m << "," << n << "] = " << actual << ", expected "
                                  << expected;
                }
            }
        }
    }
    EXPECT_EQ(mismatches, 0);
}

INSTANTIATE_TEST_SUITE_P(ContractionPaddedStrides,
                         ContractionPaddedStridesTest,
                         ::testing::Values(HIPTENSOR_ALGO_DEFAULT, HIPTENSOR_ALGO_DEFAULT_PATIENT),
                         [](::testing::TestParamInfo<hiptensorAlgo_t> const& info) {
                             return algoName(info.param);
                         });

// Complex contractions D[m,n] = alpha * sum_k A[m,k] * B[k,n] (+ beta * C[m,n]), all of
// rank 2. They decompose every tensor into packed real and imaginary buffers, so non-packed
// strides must be honored when splitting the inputs and when writing D back.
//
// The complex tests skip only a device without complex support (HIPTENSOR_STATUS_ARCH_MISMATCH):
// a device that runs complex contractions must plan every layout, so a layout for which no
// kernel remains fails instead of being skipped.
namespace
{
    // HIPTENSOR_ALGO_DEFAULT times every candidate kernel; HIPTENSOR_ALGO_ACTOR_CRITIC picks one
    // tuned kernel, which must accept the packed strides of the decomposed tensors.
    constexpr hiptensorAlgo_t cComplexAlgos[]
        = {HIPTENSOR_ALGO_DEFAULT, HIPTENSOR_ALGO_ACTOR_CRITIC};

    std::string complexAlgoName(hiptensorAlgo_t algo)
    {
        return algo == HIPTENSOR_ALGO_ACTOR_CRITIC ? "ActorCritic" : "Default";
    }

    constexpr int64_t cM = 12;
    constexpr int64_t cN = 10;
    constexpr int64_t cK = 8;

    // Strides of A[m,k], B[k,n], C[m,n] and D[m,n] with extents cM, cN and cK.
    struct ComplexLayout
    {
        char const* name;
        int64_t     stridesA[2];
        int64_t     stridesB[2];
        int64_t     stridesC[2];
        int64_t     stridesD[2];
        bool        cOnly; // Differs from the packed layout only in C: no scale variant.
    };

    constexpr ComplexLayout cComplexLayouts[] = {
        // Packed column-major control.
        {"Packed", {1, cM}, {1, cK}, {1, cM}, {1, cM}, false},
        // Packed row-major control.
        {"PackedRowMajor", {cK, 1}, {cN, 1}, {cN, 1}, {cN, 1}, false},
        // Padded leading dimension of a single input.
        {"PaddedA", {1, cM + 3}, {1, cK}, {1, cM}, {1, cM}, false},
        // Padded leading dimension of the output (and of C).
        {"PaddedCD", {1, cM}, {1, cK}, {1, cM + 4}, {1, cM + 4}, false},
        // Padded leading dimension of every tensor.
        {"PaddedAll", {1, cM + 3}, {1, cK + 5}, {1, cM + 4}, {1, cM + 4}, false},
        // Non-unit stride of the fastest mode.
        {"NonUnitInnerStride", {2, 2 * cM + 5}, {1, cK}, {2, 2 * cM + 7}, {2, 2 * cM + 7}, false},
        // Packed row-major inputs with a padded output.
        {"RowMajorInputsPaddedCD", {cK, 1}, {cN, 1}, {1, cM + 4}, {1, cM + 4}, false},
        // C and D packed in different mode orders.
        {"RowMajorCColMajorD", {1, cM}, {1, cK}, {cN, 1}, {1, cM}, true},
        // C and D with different padding.
        {"PaddedCPackedD", {1, cM}, {1, cK}, {1, cM + 6}, {1, cM}, true},
        // Leading stride far past the extent: the packed size is a few KB, the span several
        // MB, which faulted while timing the candidate kernels in hiptensorCreatePlan.
        {"LargeLeadingStride", {1, 1 << 20}, {1, cK}, {1, cM}, {1, cM}, false},
    };
} // namespace

struct ComplexPaddedStridesCase
{
    ComplexLayout       layout;
    hiptensorDataType_t dataType;
    bool                bilinear;
    hiptensorAlgo_t     algo;
};

void PrintTo(ComplexPaddedStridesCase const& tc, std::ostream* os)
{
    *os << (tc.dataType == HIPTENSOR_C_32F ? "C32F " : "C64F ")
        << (tc.bilinear ? "bilinear " : "scale ") << tc.layout.name << " "
        << complexAlgoName(tc.algo);
}

namespace
{
    // Elements spanned by a rank-2 tensor: one past the offset of its last element.
    int64_t span(int64_t const lens[2], int64_t const strides[2])
    {
        return (lens[0] - 1) * strides[0] + (lens[1] - 1) * strides[1] + 1;
    }

    template <typename T>
    void runComplexPaddedStrides(ComplexPaddedStridesCase const& tc)
    {
        using Complex = std::complex<T>;

        auto const& layout = tc.layout;

        int64_t const lensA[2] = {cM, cK};
        int64_t const lensB[2] = {cK, cN};
        int64_t const lensD[2] = {cM, cN};

        int64_t const spanA = span(lensA, layout.stridesA);
        int64_t const spanB = span(lensB, layout.stridesB);
        int64_t const spanC = span(lensD, layout.stridesC);
        int64_t const spanD = span(lensD, layout.stridesD);

        auto offset = [](int64_t i0, int64_t i1, int64_t const strides[2]) {
            return i0 * strides[0] + i1 * strides[1];
        };

        // Values outside the input tensors stay NaN, so a kernel that reads the padding is
        // caught. The padding of D holds a finite sentinel that must survive the contraction.
        T const              nan = std::numeric_limits<T>::quiet_NaN();
        Complex const        pad(nan, nan);
        Complex const        sentinel(-77.0, 77.0);
        std::vector<Complex> hA(spanA, pad), hB(spanB, pad), hC(spanC, pad), hD(spanD, sentinel);
        for(int64_t m = 0; m < cM; m++)
        {
            for(int64_t k = 0; k < cK; k++)
            {
                hA[offset(m, k, layout.stridesA)]
                    = Complex(T((m + 2 * k) % 7 - 3), T((2 * m + k) % 5 - 2));
            }
        }
        for(int64_t k = 0; k < cK; k++)
        {
            for(int64_t n = 0; n < cN; n++)
            {
                hB[offset(k, n, layout.stridesB)]
                    = Complex(T((3 * n + k) % 5 - 2), T((n + 3 * k) % 7 - 3));
            }
        }
        for(int64_t m = 0; m < cM; m++)
        {
            for(int64_t n = 0; n < cN; n++)
            {
                hC[offset(m, n, layout.stridesC)] = Complex(T((m + n) % 9 - 4), T((m - n) % 3));
            }
        }

        Complex const alpha(1.5, -0.5);
        Complex const beta        = tc.bilinear ? Complex(0.5, 1.0) : Complex(0.0, 0.0);
        auto const    computeType = tc.dataType == HIPTENSOR_C_32F ? HIPTENSOR_COMPUTE_DESC_C32F
                                                                   : HIPTENSOR_COMPUTE_DESC_C64F;

        hiptensorHandle_t           handle = nullptr;
        hiptensorTensorDescriptor_t descA = nullptr, descB = nullptr, descC = nullptr,
                                    descD     = nullptr;
        hiptensorOperationDescriptor_t opDesc = nullptr;
        hiptensorPlanPreference_t      pref   = nullptr;
        hiptensorPlan_t                plan   = nullptr;
        void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr, *dWs = nullptr;

        ScopeExit cleanup{[&]() {
            (void)hipFree(dA);
            (void)hipFree(dB);
            (void)hipFree(dC);
            (void)hipFree(dD);
            (void)hipFree(dWs);
            if(plan)
                hiptensorDestroyPlan(plan);
            if(pref)
                hiptensorDestroyPlanPreference(pref);
            if(opDesc)
                hiptensorDestroyOperationDescriptor(opDesc);
            for(auto desc : {descA, descB, descC, descD})
            {
                if(desc)
                    hiptensorDestroyTensorDescriptor(desc);
            }
            if(handle)
                hiptensorDestroy(handle);
        }};

        auto status = hiptensorCreate(&handle);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "device not supported";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

        int32_t modeA[2] = {'m', 'k'};
        int32_t modeB[2] = {'k', 'n'};
        int32_t modeD[2] = {'m', 'n'};

        ASSERT_EQ(hiptensorCreateTensorDescriptor(
                      handle, &descA, 2, lensA, layout.stridesA, tc.dataType, 128),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hiptensorCreateTensorDescriptor(
                      handle, &descB, 2, lensB, layout.stridesB, tc.dataType, 128),
                  HIPTENSOR_STATUS_SUCCESS);
        if(tc.bilinear)
        {
            ASSERT_EQ(hiptensorCreateTensorDescriptor(
                          handle, &descC, 2, lensD, layout.stridesC, tc.dataType, 128),
                      HIPTENSOR_STATUS_SUCCESS);
        }
        ASSERT_EQ(hiptensorCreateTensorDescriptor(
                      handle, &descD, 2, lensD, layout.stridesD, tc.dataType, 128),
                  HIPTENSOR_STATUS_SUCCESS);

        status = hiptensorCreateContraction(handle,
                                            &opDesc,
                                            descA,
                                            modeA,
                                            HIPTENSOR_OP_IDENTITY,
                                            descB,
                                            modeB,
                                            HIPTENSOR_OP_IDENTITY,
                                            descC,
                                            tc.bilinear ? modeD : nullptr,
                                            HIPTENSOR_OP_IDENTITY,
                                            descD,
                                            modeD,
                                            computeType);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "contraction not supported on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

        ASSERT_EQ(hiptensorCreatePlanPreference(handle, &pref, tc.algo, HIPTENSOR_JIT_MODE_NONE),
                  HIPTENSOR_STATUS_SUCCESS);

        uint64_t wsSize = 0;
        ASSERT_EQ(hiptensorEstimateWorkspaceSize(
                      handle, opDesc, pref, HIPTENSOR_WORKSPACE_DEFAULT, &wsSize),
                  HIPTENSOR_STATUS_SUCCESS);

        // Times every candidate kernel on scratch buffers sized for the padded tensors.
        status = hiptensorCreatePlan(handle, &plan, opDesc, pref, wsSize);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "no contraction kernel for this problem on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        auto upload = [](void** dst, std::vector<Complex> const& src) {
            ASSERT_EQ(hipMalloc(dst, sizeof(Complex) * src.size()), hipSuccess);
            ASSERT_EQ(
                hipMemcpy(*dst, src.data(), sizeof(Complex) * src.size(), hipMemcpyHostToDevice),
                hipSuccess);
        };
        ASSERT_NO_FATAL_FAILURE(upload(&dA, hA));
        ASSERT_NO_FATAL_FAILURE(upload(&dB, hB));
        if(tc.bilinear)
        {
            ASSERT_NO_FATAL_FAILURE(upload(&dC, hC));
        }
        ASSERT_NO_FATAL_FAILURE(upload(&dD, hD));
        if(wsSize > 0)
        {
            ASSERT_EQ(hipMalloc(&dWs, wsSize), hipSuccess);
        }

        ASSERT_EQ(hiptensorContract(handle,
                                    plan,
                                    &alpha,
                                    dA,
                                    dB,
                                    tc.bilinear ? &beta : nullptr,
                                    dC,
                                    dD,
                                    dWs,
                                    wsSize,
                                    nullptr),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(hipMemcpy(hD.data(), dD, sizeof(Complex) * spanD, hipMemcpyDeviceToHost),
                  hipSuccess);

        // Inputs are small integers, so every partial sum is exact.
        std::vector<bool> isElement(spanD, false);
        int               mismatches = 0;
        for(int64_t m = 0; m < cM; m++)
        {
            for(int64_t n = 0; n < cN; n++)
            {
                std::complex<double> acc = 0.0;
                for(int64_t k = 0; k < cK; k++)
                {
                    acc += std::complex<double>(hA[offset(m, k, layout.stridesA)])
                           * std::complex<double>(hB[offset(k, n, layout.stridesB)]);
                }
                std::complex<double> expected = std::complex<double>(alpha) * acc;
                if(tc.bilinear)
                {
                    expected += std::complex<double>(beta)
                                * std::complex<double>(hC[offset(m, n, layout.stridesC)]);
                }

                auto const dOffset = offset(m, n, layout.stridesD);
                isElement[dOffset] = true;

                std::complex<double> const actual(hD[dOffset]);
                if(!(std::abs(actual - expected) <= 1e-5 * (1.0 + std::abs(expected))))
                {
                    if(mismatches++ < 10)
                    {
                        ADD_FAILURE() << "D[" << m << "," << n << "] = " << actual << ", expected "
                                      << expected;
                    }
                }
            }
        }
        EXPECT_EQ(mismatches, 0);

        // The padding of D must not be written.
        int clobbered = 0;
        for(int64_t i = 0; i < spanD; i++)
        {
            if(!isElement[i] && hD[i] != sentinel)
            {
                if(clobbered++ < 10)
                {
                    ADD_FAILURE() << "padding of D at offset " << i << " overwritten with "
                                  << hD[i];
                }
            }
        }
        EXPECT_EQ(clobbered, 0);
    }
} // namespace

class ComplexContractionPaddedStridesTest
    : public ::testing::TestWithParam<ComplexPaddedStridesCase>
{
};

TEST_P(ComplexContractionPaddedStridesTest, MatchesReferenceAndKeepsPadding)
{
    auto const& tc = GetParam();
    if(tc.dataType == HIPTENSOR_C_32F)
    {
        runComplexPaddedStrides<float>(tc);
    }
    else
    {
        runComplexPaddedStrides<double>(tc);
    }
}

namespace
{
    std::vector<ComplexPaddedStridesCase> complexPaddedStridesCases()
    {
        std::vector<ComplexPaddedStridesCase> cases;
        for(auto dataType : {HIPTENSOR_C_32F, HIPTENSOR_C_64F})
        {
            for(bool bilinear : {true, false})
            {
                for(auto const& layout : cComplexLayouts)
                {
                    if(bilinear || !layout.cOnly)
                    {
                        for(auto algo : cComplexAlgos)
                        {
                            cases.push_back({layout, dataType, bilinear, algo});
                        }
                    }
                }
            }
        }
        return cases;
    }
} // namespace

INSTANTIATE_TEST_SUITE_P(ComplexContractionPaddedStrides,
                         ComplexContractionPaddedStridesTest,
                         ::testing::ValuesIn(complexPaddedStridesCases()),
                         [](::testing::TestParamInfo<ComplexPaddedStridesCase> const& info) {
                             return std::string(info.param.dataType == HIPTENSOR_C_32F ? "C32F_"
                                                                                       : "C64F_")
                                    + (info.param.bilinear ? "Bilinear_" : "Scale_")
                                    + info.param.layout.name + "_"
                                    + complexAlgoName(info.param.algo);
                         });

// Complex trinary contractions E[m,n] = alpha * sum_{k,l} A[m,k] * B[k,l] * C[l,n]
// (+ beta * D[m,n]), all of rank 2. They run as two binary complex contractions,
// T[m,l] = A * B and E = alpha * T * C + beta * D, so D and E reach the complex kernels with
// their own strides.
namespace
{
    constexpr int64_t cL = 6;

    // Strides of A[m,k], B[k,l], C[l,n], D[m,n] and E[m,n] with extents cM, cN, cK and cL.
    struct ComplexTrinaryLayout
    {
        char const* name;
        int64_t     stridesA[2];
        int64_t     stridesB[2];
        int64_t     stridesC[2];
        int64_t     stridesD[2];
        int64_t     stridesE[2];
        bool        dOnly; // Differs from the packed layout only in D: no variant without D.
    };

    constexpr ComplexTrinaryLayout cComplexTrinaryLayouts[] = {
        // Packed column-major control.
        {"Packed", {1, cM}, {1, cK}, {1, cL}, {1, cM}, {1, cM}, false},
        // Padded leading dimension of every tensor.
        {"PaddedAll", {1, cM + 3}, {1, cK + 5}, {1, cL + 2}, {1, cM + 4}, {1, cM + 4}, false},
        // Non-unit stride of the fastest mode.
        {"NonUnitInnerStride",
         {2, 2 * cM + 5},
         {1, cK},
         {2, 2 * cL + 3},
         {2, 2 * cM + 7},
         {2, 2 * cM + 7},
         false},
        // D and E packed in different mode orders.
        {"RowMajorDColMajorE", {1, cM}, {1, cK}, {1, cL}, {cN, 1}, {1, cM}, true},
        // D and E with different padding.
        {"PaddedDPackedE", {1, cM}, {1, cK}, {1, cL}, {1, cM + 6}, {1, cM}, true},
        // Leading stride far past the extent of A.
        {"LargeLeadingStride", {1, 1 << 20}, {1, cK}, {1, cL}, {1, cM}, {1, cM}, false},
    };
} // namespace

struct ComplexTrinaryPaddedStridesCase
{
    ComplexTrinaryLayout layout;
    hiptensorDataType_t  dataType;
    bool                 hasD;
    hiptensorAlgo_t      algo;
};

void PrintTo(ComplexTrinaryPaddedStridesCase const& tc, std::ostream* os)
{
    *os << (tc.dataType == HIPTENSOR_C_32F ? "C32F " : "C64F ") << (tc.hasD ? "with D " : "no D ")
        << tc.layout.name << " " << complexAlgoName(tc.algo);
}

namespace
{
    template <typename T>
    void runComplexTrinaryPaddedStrides(ComplexTrinaryPaddedStridesCase const& tc)
    {
        using Complex = std::complex<T>;

        auto const& layout = tc.layout;

        int64_t const lensA[2] = {cM, cK};
        int64_t const lensB[2] = {cK, cL};
        int64_t const lensC[2] = {cL, cN};
        int64_t const lensE[2] = {cM, cN};

        int64_t const spanA = span(lensA, layout.stridesA);
        int64_t const spanB = span(lensB, layout.stridesB);
        int64_t const spanC = span(lensC, layout.stridesC);
        int64_t const spanD = span(lensE, layout.stridesD);
        int64_t const spanE = span(lensE, layout.stridesE);

        auto offset = [](int64_t i0, int64_t i1, int64_t const strides[2]) {
            return i0 * strides[0] + i1 * strides[1];
        };

        // Values outside the input tensors stay NaN, so a kernel that reads the padding is
        // caught. The padding of E holds a finite sentinel that must survive the contraction.
        T const              nan = std::numeric_limits<T>::quiet_NaN();
        Complex const        pad(nan, nan);
        Complex const        sentinel(-77.0, 77.0);
        std::vector<Complex> hA(spanA, pad), hB(spanB, pad), hC(spanC, pad), hD(spanD, pad),
            hE(spanE, sentinel);
        for(int64_t m = 0; m < cM; m++)
        {
            for(int64_t k = 0; k < cK; k++)
            {
                hA[offset(m, k, layout.stridesA)]
                    = Complex(T((m + 2 * k) % 7 - 3), T((2 * m + k) % 5 - 2));
            }
        }
        for(int64_t k = 0; k < cK; k++)
        {
            for(int64_t l = 0; l < cL; l++)
            {
                hB[offset(k, l, layout.stridesB)]
                    = Complex(T((3 * l + k) % 5 - 2), T((l + 3 * k) % 7 - 3));
            }
        }
        for(int64_t l = 0; l < cL; l++)
        {
            for(int64_t n = 0; n < cN; n++)
            {
                hC[offset(l, n, layout.stridesC)] = Complex(T((l + 2 * n) % 3 - 1), T((n - l) % 3));
            }
        }
        for(int64_t m = 0; m < cM; m++)
        {
            for(int64_t n = 0; n < cN; n++)
            {
                hD[offset(m, n, layout.stridesD)] = Complex(T((m + n) % 9 - 4), T((m - n) % 3));
            }
        }

        Complex const alpha(1.5, -0.5);
        Complex const beta        = tc.hasD ? Complex(0.5, 1.0) : Complex(0.0, 0.0);
        auto const    computeType = tc.dataType == HIPTENSOR_C_32F ? HIPTENSOR_COMPUTE_DESC_C32F
                                                                   : HIPTENSOR_COMPUTE_DESC_C64F;

        hiptensorHandle_t           handle = nullptr;
        hiptensorTensorDescriptor_t descA = nullptr, descB = nullptr, descC = nullptr,
                                    descD = nullptr, descE = nullptr;
        hiptensorOperationDescriptor_t opDesc = nullptr;
        hiptensorPlanPreference_t      pref   = nullptr;
        hiptensorPlan_t                plan   = nullptr;
        void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr, *dE = nullptr,
             *dWs = nullptr;

        ScopeExit cleanup{[&]() {
            for(auto ptr : {dA, dB, dC, dD, dE, dWs})
            {
                (void)hipFree(ptr);
            }
            if(plan)
                hiptensorDestroyPlan(plan);
            if(pref)
                hiptensorDestroyPlanPreference(pref);
            if(opDesc)
                hiptensorDestroyOperationDescriptor(opDesc);
            for(auto desc : {descA, descB, descC, descD, descE})
            {
                if(desc)
                    hiptensorDestroyTensorDescriptor(desc);
            }
            if(handle)
                hiptensorDestroy(handle);
        }};

        auto status = hiptensorCreate(&handle);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "device not supported";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

        int32_t modeA[2] = {'m', 'k'};
        int32_t modeB[2] = {'k', 'l'};
        int32_t modeC[2] = {'l', 'n'};
        int32_t modeE[2] = {'m', 'n'};

        ASSERT_EQ(hiptensorCreateTensorDescriptor(
                      handle, &descA, 2, lensA, layout.stridesA, tc.dataType, 128),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hiptensorCreateTensorDescriptor(
                      handle, &descB, 2, lensB, layout.stridesB, tc.dataType, 128),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hiptensorCreateTensorDescriptor(
                      handle, &descC, 2, lensC, layout.stridesC, tc.dataType, 128),
                  HIPTENSOR_STATUS_SUCCESS);
        if(tc.hasD)
        {
            ASSERT_EQ(hiptensorCreateTensorDescriptor(
                          handle, &descD, 2, lensE, layout.stridesD, tc.dataType, 128),
                      HIPTENSOR_STATUS_SUCCESS);
        }
        ASSERT_EQ(hiptensorCreateTensorDescriptor(
                      handle, &descE, 2, lensE, layout.stridesE, tc.dataType, 128),
                  HIPTENSOR_STATUS_SUCCESS);

        status = hiptensorCreateContractionTrinary(handle,
                                                   &opDesc,
                                                   descA,
                                                   modeA,
                                                   HIPTENSOR_OP_IDENTITY,
                                                   descB,
                                                   modeB,
                                                   HIPTENSOR_OP_IDENTITY,
                                                   descC,
                                                   modeC,
                                                   HIPTENSOR_OP_IDENTITY,
                                                   descD,
                                                   tc.hasD ? modeE : nullptr,
                                                   HIPTENSOR_OP_IDENTITY,
                                                   descE,
                                                   modeE,
                                                   computeType);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "contraction not supported on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

        ASSERT_EQ(hiptensorCreatePlanPreference(handle, &pref, tc.algo, HIPTENSOR_JIT_MODE_NONE),
                  HIPTENSOR_STATUS_SUCCESS);

        uint64_t wsSize = 0;
        ASSERT_EQ(hiptensorEstimateWorkspaceSize(
                      handle, opDesc, pref, HIPTENSOR_WORKSPACE_DEFAULT, &wsSize),
                  HIPTENSOR_STATUS_SUCCESS);

        status = hiptensorCreatePlan(handle, &plan, opDesc, pref, wsSize);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "no contraction kernel for this problem on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        auto upload = [](void** dst, std::vector<Complex> const& src) {
            ASSERT_EQ(hipMalloc(dst, sizeof(Complex) * src.size()), hipSuccess);
            ASSERT_EQ(
                hipMemcpy(*dst, src.data(), sizeof(Complex) * src.size(), hipMemcpyHostToDevice),
                hipSuccess);
        };
        ASSERT_NO_FATAL_FAILURE(upload(&dA, hA));
        ASSERT_NO_FATAL_FAILURE(upload(&dB, hB));
        ASSERT_NO_FATAL_FAILURE(upload(&dC, hC));
        if(tc.hasD)
        {
            ASSERT_NO_FATAL_FAILURE(upload(&dD, hD));
        }
        ASSERT_NO_FATAL_FAILURE(upload(&dE, hE));
        ASSERT_GT(wsSize, 0u); // Holds the intermediate tensor A * B at least.
        ASSERT_EQ(hipMalloc(&dWs, wsSize), hipSuccess);

        ASSERT_EQ(hiptensorContractTrinary(handle,
                                           plan,
                                           &alpha,
                                           dA,
                                           dB,
                                           dC,
                                           tc.hasD ? &beta : nullptr,
                                           dD,
                                           dE,
                                           dWs,
                                           wsSize,
                                           nullptr),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(hipMemcpy(hE.data(), dE, sizeof(Complex) * spanE, hipMemcpyDeviceToHost),
                  hipSuccess);

        // Inputs are small integers, so every partial sum is exact.
        std::vector<bool> isElement(spanE, false);
        int               mismatches = 0;
        for(int64_t m = 0; m < cM; m++)
        {
            for(int64_t n = 0; n < cN; n++)
            {
                std::complex<double> acc = 0.0;
                for(int64_t k = 0; k < cK; k++)
                {
                    for(int64_t l = 0; l < cL; l++)
                    {
                        acc += std::complex<double>(hA[offset(m, k, layout.stridesA)])
                               * std::complex<double>(hB[offset(k, l, layout.stridesB)])
                               * std::complex<double>(hC[offset(l, n, layout.stridesC)]);
                    }
                }
                std::complex<double> expected = std::complex<double>(alpha) * acc;
                if(tc.hasD)
                {
                    expected += std::complex<double>(beta)
                                * std::complex<double>(hD[offset(m, n, layout.stridesD)]);
                }

                auto const eOffset = offset(m, n, layout.stridesE);
                isElement[eOffset] = true;

                std::complex<double> const actual(hE[eOffset]);
                if(!(std::abs(actual - expected) <= 1e-5 * (1.0 + std::abs(expected))))
                {
                    if(mismatches++ < 10)
                    {
                        ADD_FAILURE() << "E[" << m << "," << n << "] = " << actual << ", expected "
                                      << expected;
                    }
                }
            }
        }
        EXPECT_EQ(mismatches, 0);

        // The padding of E must not be written.
        int clobbered = 0;
        for(int64_t i = 0; i < spanE; i++)
        {
            if(!isElement[i] && hE[i] != sentinel)
            {
                if(clobbered++ < 10)
                {
                    ADD_FAILURE() << "padding of E at offset " << i << " overwritten with "
                                  << hE[i];
                }
            }
        }
        EXPECT_EQ(clobbered, 0);
    }
} // namespace

class ComplexTrinaryContractionPaddedStridesTest
    : public ::testing::TestWithParam<ComplexTrinaryPaddedStridesCase>
{
};

TEST_P(ComplexTrinaryContractionPaddedStridesTest, MatchesReferenceAndKeepsPadding)
{
    auto const& tc = GetParam();
    if(tc.dataType == HIPTENSOR_C_32F)
    {
        runComplexTrinaryPaddedStrides<float>(tc);
    }
    else
    {
        runComplexTrinaryPaddedStrides<double>(tc);
    }
}

namespace
{
    std::vector<ComplexTrinaryPaddedStridesCase> complexTrinaryPaddedStridesCases()
    {
        std::vector<ComplexTrinaryPaddedStridesCase> cases;
        for(auto dataType : {HIPTENSOR_C_32F, HIPTENSOR_C_64F})
        {
            for(bool hasD : {true, false})
            {
                for(auto const& layout : cComplexTrinaryLayouts)
                {
                    if(hasD || !layout.dOnly)
                    {
                        for(auto algo : cComplexAlgos)
                        {
                            cases.push_back({layout, dataType, hasD, algo});
                        }
                    }
                }
            }
        }
        return cases;
    }
} // namespace

INSTANTIATE_TEST_SUITE_P(ComplexTrinaryContractionPaddedStrides,
                         ComplexTrinaryContractionPaddedStridesTest,
                         ::testing::ValuesIn(complexTrinaryPaddedStridesCases()),
                         [](::testing::TestParamInfo<ComplexTrinaryPaddedStridesCase> const& info) {
                             return std::string(info.param.dataType == HIPTENSOR_C_32F ? "C32F_"
                                                                                       : "C64F_")
                                    + (info.param.hasD ? "WithD_" : "NoD_") + info.param.layout.name
                                    + "_" + complexAlgoName(info.param.algo);
                         });

// Complex contractions of rank-4 tensors, with two modes of extent greater than 1 in each of
// the M, N and K groups, padding between consecutive modes of every tensor, and modes listed in
// different orders: D[a,b,n,o] = alpha * sum_{k,l} A[a,k,b,l] * B[l,n,k,o] (+ beta * C[o,a,n,b]).
// C lists its modes in another order than D, so the complex kernels read C with strides of its
// own, mapped to D's mode order.
namespace
{
    struct MultiModeTensor
    {
        std::vector<int32_t> modes;
        std::vector<int64_t> lengths;
        std::vector<int64_t> strides;

        // One past the offset of the last element.
        int64_t span() const
        {
            int64_t last = 0;
            for(std::size_t i = 0; i < lengths.size(); i++)
            {
                last += (lengths[i] - 1) * strides[i];
            }
            return last + 1;
        }

        // Offset of the element at `index`, which gives the index of every mode by its name.
        int64_t offset(std::map<int32_t, int64_t> const& index) const
        {
            int64_t off = 0;
            for(std::size_t i = 0; i < modes.size(); i++)
            {
                off += index.at(modes[i]) * strides[i];
            }
            return off;
        }
    };

    // Extents of the modes, chosen distinct so that a mode mixed up with another is caught.
    std::map<int32_t, int64_t> const cMultiModeExtents
        = {{'a', 3}, {'b', 5}, {'n', 4}, {'o', 2}, {'k', 6}, {'l', 3}};

    // A tensor with the given modes, the first mode fastest, and `pad` unused elements after
    // each mode's extent: every stride is the span of the modes before it plus a gap.
    MultiModeTensor paddedTensor(std::vector<int32_t> const& modes, int64_t pad)
    {
        MultiModeTensor t{modes, {}, {}};
        int64_t         stride = 1;
        for(auto mode : modes)
        {
            auto const extent = cMultiModeExtents.at(mode);
            t.lengths.push_back(extent);
            t.strides.push_back(stride);
            stride = stride * extent + pad;
        }
        return t;
    }

    // Calls fn with the index of every mode of `modes`, over all their extents.
    template <typename Fn>
    void forEachIndex(std::vector<int32_t> const& modes, Fn&& fn)
    {
        std::map<int32_t, int64_t> index;
        for(auto mode : modes)
        {
            index[mode] = 0;
        }
        while(true)
        {
            fn(index);
            std::size_t i = 0;
            for(; i < modes.size(); i++)
            {
                if(++index[modes[i]] < cMultiModeExtents.at(modes[i]))
                {
                    break;
                }
                index[modes[i]] = 0;
            }
            if(i == modes.size())
            {
                return;
            }
        }
    }

    template <typename T>
    void runComplexMultiModePaddedStrides(hiptensorDataType_t dataType,
                                          bool                bilinear,
                                          hiptensorAlgo_t     algo)
    {
        using Complex = std::complex<T>;

        auto const A = paddedTensor({'a', 'k', 'b', 'l'}, 1);
        auto const B = paddedTensor({'l', 'n', 'k', 'o'}, 2);
        auto const C = paddedTensor({'o', 'a', 'n', 'b'}, 3);
        auto const D = paddedTensor({'a', 'b', 'n', 'o'}, 1);

        // Values outside the input tensors stay NaN, so a kernel that reads the padding is
        // caught. The padding of D holds a finite sentinel that must survive the contraction.
        T const              nan = std::numeric_limits<T>::quiet_NaN();
        Complex const        sentinel(-77.0, 77.0);
        std::vector<Complex> hA(A.span(), Complex(nan, nan)), hB(B.span(), Complex(nan, nan)),
            hC(C.span(), Complex(nan, nan)), hD(D.span(), sentinel);

        // Small integers, so every partial sum is exact.
        auto value = [](std::map<int32_t, int64_t> const& index, int seed) {
            int64_t h = seed;
            for(auto const& [mode, i] : index)
            {
                h = h * 31 + (mode % 7 + 1) * (i + 1);
            }
            return Complex(T(h % 7 - 3), T((h / 7) % 5 - 2));
        };
        forEachIndex(A.modes, [&](auto const& idx) { hA[A.offset(idx)] = value(idx, 1); });
        forEachIndex(B.modes, [&](auto const& idx) { hB[B.offset(idx)] = value(idx, 2); });
        forEachIndex(C.modes, [&](auto const& idx) { hC[C.offset(idx)] = value(idx, 3); });

        Complex const alpha(1.5, -0.5);
        Complex const beta(0.5, 1.0);
        auto const    computeType = dataType == HIPTENSOR_C_32F ? HIPTENSOR_COMPUTE_DESC_C32F
                                                                : HIPTENSOR_COMPUTE_DESC_C64F;

        hiptensorHandle_t           handle = nullptr;
        hiptensorTensorDescriptor_t descA = nullptr, descB = nullptr, descC = nullptr,
                                    descD     = nullptr;
        hiptensorOperationDescriptor_t opDesc = nullptr;
        hiptensorPlanPreference_t      pref   = nullptr;
        hiptensorPlan_t                plan   = nullptr;
        void *dA = nullptr, *dB = nullptr, *dC = nullptr, *dD = nullptr, *dWs = nullptr;

        ScopeExit cleanup{[&]() {
            for(auto ptr : {dA, dB, dC, dD, dWs})
            {
                (void)hipFree(ptr);
            }
            if(plan)
                hiptensorDestroyPlan(plan);
            if(pref)
                hiptensorDestroyPlanPreference(pref);
            if(opDesc)
                hiptensorDestroyOperationDescriptor(opDesc);
            for(auto desc : {descA, descB, descC, descD})
            {
                if(desc)
                    hiptensorDestroyTensorDescriptor(desc);
            }
            if(handle)
                hiptensorDestroy(handle);
        }};

        auto status = hiptensorCreate(&handle);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "device not supported";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

        auto describe = [&](hiptensorTensorDescriptor_t* desc, MultiModeTensor const& t) {
            ASSERT_EQ(hiptensorCreateTensorDescriptor(handle,
                                                      desc,
                                                      t.modes.size(),
                                                      t.lengths.data(),
                                                      t.strides.data(),
                                                      dataType,
                                                      128),
                      HIPTENSOR_STATUS_SUCCESS);
        };
        ASSERT_NO_FATAL_FAILURE(describe(&descA, A));
        ASSERT_NO_FATAL_FAILURE(describe(&descB, B));
        if(bilinear)
        {
            ASSERT_NO_FATAL_FAILURE(describe(&descC, C));
        }
        ASSERT_NO_FATAL_FAILURE(describe(&descD, D));

        status = hiptensorCreateContraction(handle,
                                            &opDesc,
                                            descA,
                                            A.modes.data(),
                                            HIPTENSOR_OP_IDENTITY,
                                            descB,
                                            B.modes.data(),
                                            HIPTENSOR_OP_IDENTITY,
                                            descC,
                                            bilinear ? C.modes.data() : nullptr,
                                            HIPTENSOR_OP_IDENTITY,
                                            descD,
                                            D.modes.data(),
                                            computeType);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "contraction not supported on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);

        ASSERT_EQ(hiptensorCreatePlanPreference(handle, &pref, algo, HIPTENSOR_JIT_MODE_NONE),
                  HIPTENSOR_STATUS_SUCCESS);

        uint64_t wsSize = 0;
        ASSERT_EQ(hiptensorEstimateWorkspaceSize(
                      handle, opDesc, pref, HIPTENSOR_WORKSPACE_DEFAULT, &wsSize),
                  HIPTENSOR_STATUS_SUCCESS);

        status = hiptensorCreatePlan(handle, &plan, opDesc, pref, wsSize);
        if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
        {
            GTEST_SKIP() << "no contraction kernel for this problem on this device";
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);

        auto upload = [](void** dst, std::vector<Complex> const& src) {
            ASSERT_EQ(hipMalloc(dst, sizeof(Complex) * src.size()), hipSuccess);
            ASSERT_EQ(
                hipMemcpy(*dst, src.data(), sizeof(Complex) * src.size(), hipMemcpyHostToDevice),
                hipSuccess);
        };
        ASSERT_NO_FATAL_FAILURE(upload(&dA, hA));
        ASSERT_NO_FATAL_FAILURE(upload(&dB, hB));
        if(bilinear)
        {
            ASSERT_NO_FATAL_FAILURE(upload(&dC, hC));
        }
        ASSERT_NO_FATAL_FAILURE(upload(&dD, hD));
        if(wsSize > 0)
        {
            ASSERT_EQ(hipMalloc(&dWs, wsSize), hipSuccess);
        }

        ASSERT_EQ(hiptensorContract(handle,
                                    plan,
                                    &alpha,
                                    dA,
                                    dB,
                                    bilinear ? &beta : nullptr,
                                    dC,
                                    dD,
                                    dWs,
                                    wsSize,
                                    nullptr),
                  HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(hipMemcpy(hD.data(), dD, sizeof(Complex) * hD.size(), hipMemcpyDeviceToHost),
                  hipSuccess);

        std::vector<bool> isElement(hD.size(), false);
        int               mismatches = 0;
        forEachIndex(D.modes, [&](auto const& outIdx) {
            std::complex<double> acc = 0.0;
            forEachIndex({'k', 'l'}, [&](auto const& sumIdx) {
                auto idx = outIdx;
                idx.insert(sumIdx.begin(), sumIdx.end());
                acc += std::complex<double>(hA[A.offset(idx)])
                       * std::complex<double>(hB[B.offset(idx)]);
            });
            std::complex<double> expected = std::complex<double>(alpha) * acc;
            if(bilinear)
            {
                expected += std::complex<double>(beta) * std::complex<double>(hC[C.offset(outIdx)]);
            }

            auto const dOffset = D.offset(outIdx);
            isElement[dOffset] = true;

            std::complex<double> const actual(hD[dOffset]);
            if(!(std::abs(actual - expected) <= 1e-5 * (1.0 + std::abs(expected))))
            {
                if(mismatches++ < 10)
                {
                    ADD_FAILURE() << "D[a=" << outIdx.at('a') << ",b=" << outIdx.at('b')
                                  << ",n=" << outIdx.at('n') << ",o=" << outIdx.at('o')
                                  << "] = " << actual << ", expected " << expected;
                }
            }
        });
        EXPECT_EQ(mismatches, 0);

        // The padding of D must not be written.
        int clobbered = 0;
        for(std::size_t i = 0; i < hD.size(); i++)
        {
            if(!isElement[i] && hD[i] != sentinel)
            {
                if(clobbered++ < 10)
                {
                    ADD_FAILURE() << "padding of D at offset " << i << " overwritten with "
                                  << hD[i];
                }
            }
        }
        EXPECT_EQ(clobbered, 0);
    }
} // namespace

struct ComplexMultiModeCase
{
    hiptensorDataType_t dataType;
    bool                bilinear;
    hiptensorAlgo_t     algo;
};

void PrintTo(ComplexMultiModeCase const& tc, std::ostream* os)
{
    *os << (tc.dataType == HIPTENSOR_C_32F ? "C32F " : "C64F ")
        << (tc.bilinear ? "bilinear " : "scale ") << complexAlgoName(tc.algo);
}

class ComplexContractionMultiModePaddedStridesTest
    : public ::testing::TestWithParam<ComplexMultiModeCase>
{
};

TEST_P(ComplexContractionMultiModePaddedStridesTest, MatchesReferenceAndKeepsPadding)
{
    auto const& tc = GetParam();
    if(tc.dataType == HIPTENSOR_C_32F)
    {
        runComplexMultiModePaddedStrides<float>(tc.dataType, tc.bilinear, tc.algo);
    }
    else
    {
        runComplexMultiModePaddedStrides<double>(tc.dataType, tc.bilinear, tc.algo);
    }
}

namespace
{
    std::vector<ComplexMultiModeCase> complexMultiModeCases()
    {
        std::vector<ComplexMultiModeCase> cases;
        for(auto dataType : {HIPTENSOR_C_32F, HIPTENSOR_C_64F})
        {
            for(bool bilinear : {true, false})
            {
                for(auto algo : cComplexAlgos)
                {
                    cases.push_back({dataType, bilinear, algo});
                }
            }
        }
        return cases;
    }
} // namespace

INSTANTIATE_TEST_SUITE_P(ComplexContractionMultiModePaddedStrides,
                         ComplexContractionMultiModePaddedStridesTest,
                         ::testing::ValuesIn(complexMultiModeCases()),
                         [](::testing::TestParamInfo<ComplexMultiModeCase> const& info) {
                             return std::string(info.param.dataType == HIPTENSOR_C_32F ? "C32F_"
                                                                                       : "C64F_")
                                    + (info.param.bilinear ? "Bilinear_" : "Scale_")
                                    + complexAlgoName(info.param.algo);
                         });
