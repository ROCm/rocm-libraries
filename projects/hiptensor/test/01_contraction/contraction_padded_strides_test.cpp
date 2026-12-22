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

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <map>
#include <optional>
#include <ostream>
#include <sstream>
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

// Complex contractions decompose every tensor into packed real and imaginary buffers, so
// non-packed strides must be honored when splitting the inputs and when writing the output back.
// Every complex case below is a ComplexProblem run by runComplexProblem, which checks the output
// against a host reference and that the output's padding is left untouched.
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

    std::string complexTypeName(hiptensorDataType_t dataType)
    {
        return dataType == HIPTENSOR_C_32F ? "C32F" : "C64F";
    }

    using ModeIndex = std::map<int32_t, int64_t>;

    // A tensor of a complex contraction: its modes, their extents, and its strides.
    struct ComplexTensor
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
        int64_t offset(ModeIndex const& index) const
        {
            int64_t off = 0;
            for(std::size_t i = 0; i < modes.size(); i++)
            {
                off += index.at(modes[i]) * strides[i];
            }
            return off;
        }
    };

    // out = alpha * sum over the contracted modes of the product of the factors
    //       (+ beta * addend).
    // Two factors make a binary contraction (A, B; addend C; output D), three a trinary one
    // (A, B, C; addend D; output E). The contracted modes are those the output doesn't carry.
    struct ComplexProblem
    {
        ModeIndex                    extents;
        std::vector<ComplexTensor>   factors;
        std::optional<ComplexTensor> addend;
        ComplexTensor                output;

        ComplexTensor tensor(std::vector<int32_t> const& modes,
                             std::vector<int64_t> const& strides) const
        {
            ComplexTensor t{modes, {}, strides};
            for(auto mode : modes)
            {
                t.lengths.push_back(extents.at(mode));
            }
            return t;
        }

        // A tensor with the given modes, the first mode fastest, and `pad` unused elements after
        // each mode's extent: every stride is the span of the modes before it plus a gap.
        ComplexTensor paddedTensor(std::vector<int32_t> const& modes, int64_t pad) const
        {
            std::vector<int64_t> strides;
            int64_t              stride = 1;
            for(auto mode : modes)
            {
                strides.push_back(stride);
                stride = stride * extents.at(mode) + pad;
            }
            return tensor(modes, strides);
        }

        std::vector<int32_t> contractedModes() const
        {
            std::vector<int32_t> modes;
            for(auto const& factor : factors)
            {
                for(auto mode : factor.modes)
                {
                    if(std::find(output.modes.begin(), output.modes.end(), mode)
                           == output.modes.end()
                       && std::find(modes.begin(), modes.end(), mode) == modes.end())
                    {
                        modes.push_back(mode);
                    }
                }
            }
            return modes;
        }

        // Calls fn with the index of every mode of `modes`, over all their extents.
        template <typename Fn>
        void forEachIndex(std::vector<int32_t> const& modes, Fn&& fn) const
        {
            ModeIndex index;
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
                    if(++index[modes[i]] < extents.at(modes[i]))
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
    };

    template <typename T>
    void runComplexProblem(ComplexProblem const& problem,
                           hiptensorDataType_t   dataType,
                           hiptensorAlgo_t       algo)
    {
        using Complex = std::complex<T>;

        bool const trinary  = problem.factors.size() == 3;
        bool const hasAdded = problem.addend.has_value();

        // Values outside the input tensors stay NaN, so a kernel that reads the padding is
        // caught. The padding of the output holds a finite sentinel that must survive.
        T const       nan = std::numeric_limits<T>::quiet_NaN();
        Complex const sentinel(-77.0, 77.0);

        // Small integers, so every partial sum is exact.
        auto value = [](ModeIndex const& index, int seed) {
            int64_t h = seed;
            for(auto const& [mode, i] : index)
            {
                h = h * 31 + (mode % 7 + 1) * (i + 1);
            }
            return Complex(T(h % 7 - 3), T((h / 7) % 5 - 2));
        };
        auto fill = [&](ComplexTensor const& t, int seed) {
            std::vector<Complex> h(t.span(), Complex(nan, nan));
            problem.forEachIndex(t.modes,
                                 [&](auto const& idx) { h[t.offset(idx)] = value(idx, seed); });
            return h;
        };

        std::vector<std::vector<Complex>> hFactors;
        for(std::size_t f = 0; f < problem.factors.size(); f++)
        {
            hFactors.push_back(fill(problem.factors[f], int(f) + 1));
        }
        std::vector<Complex> hAddend;
        if(hasAdded)
        {
            hAddend = fill(*problem.addend, 9);
        }
        std::vector<Complex> hOut(problem.output.span(), sentinel);

        Complex const alpha(1.5, -0.5);
        Complex const beta(0.5, 1.0);
        auto const    computeType = dataType == HIPTENSOR_C_32F ? HIPTENSOR_COMPUTE_DESC_C32F
                                                                : HIPTENSOR_COMPUTE_DESC_C64F;

        hiptensorHandle_t                        handle = nullptr;
        std::vector<hiptensorTensorDescriptor_t> descFactors(problem.factors.size(), nullptr);
        hiptensorTensorDescriptor_t              descAddend = nullptr, descOut = nullptr;
        hiptensorOperationDescriptor_t           opDesc = nullptr;
        hiptensorPlanPreference_t                pref   = nullptr;
        hiptensorPlan_t                          plan   = nullptr;
        std::vector<void*>                       dFactors(problem.factors.size(), nullptr);
        void *                                   dAddend = nullptr, *dOut = nullptr, *dWs = nullptr;

        ScopeExit cleanup{[&]() {
            for(auto ptr : dFactors)
            {
                (void)hipFree(ptr);
            }
            for(auto ptr : {dAddend, dOut, dWs})
            {
                (void)hipFree(ptr);
            }
            if(plan)
                hiptensorDestroyPlan(plan);
            if(pref)
                hiptensorDestroyPlanPreference(pref);
            if(opDesc)
                hiptensorDestroyOperationDescriptor(opDesc);
            for(auto desc : descFactors)
            {
                if(desc)
                    hiptensorDestroyTensorDescriptor(desc);
            }
            for(auto desc : {descAddend, descOut})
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

        auto describe = [&](hiptensorTensorDescriptor_t* desc, ComplexTensor const& t) {
            ASSERT_EQ(hiptensorCreateTensorDescriptor(handle,
                                                      desc,
                                                      t.modes.size(),
                                                      t.lengths.data(),
                                                      t.strides.data(),
                                                      dataType,
                                                      128),
                      HIPTENSOR_STATUS_SUCCESS);
        };
        for(std::size_t f = 0; f < problem.factors.size(); f++)
        {
            ASSERT_NO_FATAL_FAILURE(describe(&descFactors[f], problem.factors[f]));
        }
        if(hasAdded)
        {
            ASSERT_NO_FATAL_FAILURE(describe(&descAddend, *problem.addend));
        }
        ASSERT_NO_FATAL_FAILURE(describe(&descOut, problem.output));

        auto const* modeAddend = hasAdded ? problem.addend->modes.data() : nullptr;
        if(trinary)
        {
            status = hiptensorCreateContractionTrinary(handle,
                                                       &opDesc,
                                                       descFactors[0],
                                                       problem.factors[0].modes.data(),
                                                       HIPTENSOR_OP_IDENTITY,
                                                       descFactors[1],
                                                       problem.factors[1].modes.data(),
                                                       HIPTENSOR_OP_IDENTITY,
                                                       descFactors[2],
                                                       problem.factors[2].modes.data(),
                                                       HIPTENSOR_OP_IDENTITY,
                                                       descAddend,
                                                       modeAddend,
                                                       HIPTENSOR_OP_IDENTITY,
                                                       descOut,
                                                       problem.output.modes.data(),
                                                       computeType);
        }
        else
        {
            status = hiptensorCreateContraction(handle,
                                                &opDesc,
                                                descFactors[0],
                                                problem.factors[0].modes.data(),
                                                HIPTENSOR_OP_IDENTITY,
                                                descFactors[1],
                                                problem.factors[1].modes.data(),
                                                HIPTENSOR_OP_IDENTITY,
                                                descAddend,
                                                modeAddend,
                                                HIPTENSOR_OP_IDENTITY,
                                                descOut,
                                                problem.output.modes.data(),
                                                computeType);
        }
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

        // DEFAULT times every candidate kernel on scratch buffers sized for the padded tensors.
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
        for(std::size_t f = 0; f < problem.factors.size(); f++)
        {
            ASSERT_NO_FATAL_FAILURE(upload(&dFactors[f], hFactors[f]));
        }
        if(hasAdded)
        {
            ASSERT_NO_FATAL_FAILURE(upload(&dAddend, hAddend));
        }
        ASSERT_NO_FATAL_FAILURE(upload(&dOut, hOut));
        if(trinary)
        {
            ASSERT_GT(wsSize, 0u); // Holds the intermediate tensor A * B at least.
        }
        if(wsSize > 0)
        {
            ASSERT_EQ(hipMalloc(&dWs, wsSize), hipSuccess);
        }

        auto const* betaPtr = hasAdded ? &beta : nullptr;
        if(trinary)
        {
            status = hiptensorContractTrinary(handle,
                                              plan,
                                              &alpha,
                                              dFactors[0],
                                              dFactors[1],
                                              dFactors[2],
                                              betaPtr,
                                              dAddend,
                                              dOut,
                                              dWs,
                                              wsSize,
                                              nullptr);
        }
        else
        {
            status = hiptensorContract(handle,
                                       plan,
                                       &alpha,
                                       dFactors[0],
                                       dFactors[1],
                                       betaPtr,
                                       dAddend,
                                       dOut,
                                       dWs,
                                       wsSize,
                                       nullptr);
        }
        ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        ASSERT_EQ(
            hipMemcpy(hOut.data(), dOut, sizeof(Complex) * hOut.size(), hipMemcpyDeviceToHost),
            hipSuccess);

        auto const        contracted = problem.contractedModes();
        std::vector<bool> isElement(hOut.size(), false);
        int               mismatches = 0;
        problem.forEachIndex(problem.output.modes, [&](auto const& outIdx) {
            std::complex<double> acc = 0.0;
            problem.forEachIndex(contracted, [&](auto const& sumIdx) {
                auto idx = outIdx;
                idx.insert(sumIdx.begin(), sumIdx.end());
                std::complex<double> term = 1.0;
                for(std::size_t f = 0; f < problem.factors.size(); f++)
                {
                    term *= std::complex<double>(hFactors[f][problem.factors[f].offset(idx)]);
                }
                acc += term;
            });
            std::complex<double> expected = std::complex<double>(alpha) * acc;
            if(hasAdded)
            {
                expected += std::complex<double>(beta)
                            * std::complex<double>(hAddend[problem.addend->offset(outIdx)]);
            }

            auto const outOffset = problem.output.offset(outIdx);
            isElement[outOffset] = true;

            std::complex<double> const actual(hOut[outOffset]);
            if(!(std::abs(actual - expected) <= 1e-5 * (1.0 + std::abs(expected))))
            {
                if(mismatches++ < 10)
                {
                    std::ostringstream where;
                    for(auto mode : problem.output.modes)
                    {
                        where << char(mode) << "=" << outIdx.at(mode) << " ";
                    }
                    ADD_FAILURE() << "output[" << where.str() << "] = " << actual << ", expected "
                                  << expected;
                }
            }
        });
        EXPECT_EQ(mismatches, 0);

        // The padding of the output must not be written.
        int clobbered = 0;
        for(std::size_t i = 0; i < hOut.size(); i++)
        {
            if(!isElement[i] && hOut[i] != sentinel)
            {
                if(clobbered++ < 10)
                {
                    ADD_FAILURE() << "padding of the output at offset " << i << " overwritten with "
                                  << hOut[i];
                }
            }
        }
        EXPECT_EQ(clobbered, 0);
    }

    // Runs `problem` with complex elements of `dataType`.
    void runComplexCase(ComplexProblem const& problem,
                        hiptensorDataType_t   dataType,
                        hiptensorAlgo_t       algo)
    {
        if(dataType == HIPTENSOR_C_32F)
        {
            runComplexProblem<float>(problem, dataType, algo);
        }
        else
        {
            runComplexProblem<double>(problem, dataType, algo);
        }
    }
} // namespace

// Binary contractions D[m,n] = alpha * sum_k A[m,k] * B[k,n] (+ beta * C[m,n]), all of rank 2,
// in the layouts below.
namespace
{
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

    ComplexProblem binaryProblem(ComplexLayout const& layout, bool bilinear)
    {
        ComplexProblem p;
        p.extents = {{'m', cM}, {'n', cN}, {'k', cK}};
        auto s    = [](int64_t const(&strides)[2]) {
            return std::vector<int64_t>{strides[0], strides[1]};
        };
        p.factors
            = {p.tensor({'m', 'k'}, s(layout.stridesA)), p.tensor({'k', 'n'}, s(layout.stridesB))};
        if(bilinear)
        {
            p.addend = p.tensor({'m', 'n'}, s(layout.stridesC));
        }
        p.output = p.tensor({'m', 'n'}, s(layout.stridesD));
        return p;
    }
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
    *os << complexTypeName(tc.dataType) << (tc.bilinear ? " bilinear " : " scale ")
        << tc.layout.name << " " << complexAlgoName(tc.algo);
}

class ComplexContractionPaddedStridesTest
    : public ::testing::TestWithParam<ComplexPaddedStridesCase>
{
};

TEST_P(ComplexContractionPaddedStridesTest, MatchesReferenceAndKeepsPadding)
{
    auto const& tc = GetParam();
    runComplexCase(binaryProblem(tc.layout, tc.bilinear), tc.dataType, tc.algo);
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
                             return complexTypeName(info.param.dataType)
                                    + (info.param.bilinear ? "_Bilinear_" : "_Scale_")
                                    + info.param.layout.name + "_"
                                    + complexAlgoName(info.param.algo);
                         });

// Trinary contractions E[m,n] = alpha * sum_{k,l} A[m,k] * B[k,l] * C[l,n] (+ beta * D[m,n]),
// all of rank 2. They run as two binary complex contractions, T[m,l] = A * B and
// E = alpha * T * C + beta * D, so D and E reach the complex kernels with their own strides.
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

    ComplexProblem trinaryProblem(ComplexTrinaryLayout const& layout, bool hasD)
    {
        ComplexProblem p;
        p.extents = {{'m', cM}, {'n', cN}, {'k', cK}, {'l', cL}};
        auto s    = [](int64_t const(&strides)[2]) {
            return std::vector<int64_t>{strides[0], strides[1]};
        };
        p.factors = {p.tensor({'m', 'k'}, s(layout.stridesA)),
                     p.tensor({'k', 'l'}, s(layout.stridesB)),
                     p.tensor({'l', 'n'}, s(layout.stridesC))};
        if(hasD)
        {
            p.addend = p.tensor({'m', 'n'}, s(layout.stridesD));
        }
        p.output = p.tensor({'m', 'n'}, s(layout.stridesE));
        return p;
    }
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
    *os << complexTypeName(tc.dataType) << (tc.hasD ? " with D " : " no D ") << tc.layout.name
        << " " << complexAlgoName(tc.algo);
}

class ComplexTrinaryContractionPaddedStridesTest
    : public ::testing::TestWithParam<ComplexTrinaryPaddedStridesCase>
{
};

TEST_P(ComplexTrinaryContractionPaddedStridesTest, MatchesReferenceAndKeepsPadding)
{
    auto const& tc = GetParam();
    runComplexCase(trinaryProblem(tc.layout, tc.hasD), tc.dataType, tc.algo);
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
                             return complexTypeName(info.param.dataType)
                                    + (info.param.hasD ? "_WithD_" : "_NoD_")
                                    + info.param.layout.name + "_"
                                    + complexAlgoName(info.param.algo);
                         });

// Binary contractions of rank-4 tensors, with two modes of extent greater than 1 in each of the
// M, N and K groups, padding between consecutive modes of every tensor, and modes listed in
// different orders: D[a,b,n,o] = alpha * sum_{k,l} A[a,k,b,l] * B[l,n,k,o] (+ beta * C[o,a,n,b]).
// C lists its modes in another order than D, so the complex kernels read C with strides of its
// own, mapped to D's mode order.
namespace
{
    ComplexProblem multiModeProblem(bool bilinear)
    {
        ComplexProblem p;
        // Distinct extents, so that a mode mixed up with another is caught.
        p.extents = {{'a', 3}, {'b', 5}, {'n', 4}, {'o', 2}, {'k', 6}, {'l', 3}};
        p.factors
            = {p.paddedTensor({'a', 'k', 'b', 'l'}, 1), p.paddedTensor({'l', 'n', 'k', 'o'}, 2)};
        if(bilinear)
        {
            p.addend = p.paddedTensor({'o', 'a', 'n', 'b'}, 3);
        }
        p.output = p.paddedTensor({'a', 'b', 'n', 'o'}, 1);
        return p;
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
    *os << complexTypeName(tc.dataType) << (tc.bilinear ? " bilinear " : " scale ")
        << complexAlgoName(tc.algo);
}

class ComplexContractionMultiModePaddedStridesTest
    : public ::testing::TestWithParam<ComplexMultiModeCase>
{
};

TEST_P(ComplexContractionMultiModePaddedStridesTest, MatchesReferenceAndKeepsPadding)
{
    auto const& tc = GetParam();
    runComplexCase(multiModeProblem(tc.bilinear), tc.dataType, tc.algo);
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
                             return complexTypeName(info.param.dataType)
                                    + (info.param.bilinear ? "_Bilinear_" : "_Scale_")
                                    + complexAlgoName(info.param.algo);
                         });
