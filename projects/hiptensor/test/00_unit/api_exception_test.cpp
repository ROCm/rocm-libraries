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

// No exception leaves a function of the C API: an exception thrown inside the library is
// returned as a status (HIPTENSOR_STATUS_ALLOC_FAILED for std::bad_alloc,
// HIPTENSOR_STATUS_INTERNAL_ERROR for anything else), and a create function that fails this way
// leaves its output argument unchanged. The exceptions are thrown by a logger callback, which
// the library calls from inside its API functions. An execute function that fails this way
// returns before launching its kernel, and leaves no HIP error behind.

#include <algorithm>
#include <cstring>
#include <functional>
#include <new>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include "api_test_helpers.hpp"

namespace
{
    enum class Throw
    {
        Nothing,
        RuntimeError,
        BadAlloc,
        NonStandard,
        // A failed HIP call, whose error HIP keeps, then a std::runtime_error.
        HipErrorThenRuntimeError,
    };

    // What the logger callback throws for an API trace message.
    Throw gThrow = Throw::Nothing;

    void throwingCallback(int32_t logContext, const char*, const char*)
    {
        if(logContext != HIPTENSOR_LOG_LEVEL_API_TRACE)
        {
            return;
        }
        switch(gThrow)
        {
        case Throw::Nothing:
            return;
        case Throw::RuntimeError:
            throw std::runtime_error("logger callback failed");
        case Throw::BadAlloc:
            throw std::bad_alloc();
        case Throw::NonStandard:
            throw 42;
        case Throw::HipErrorThenRuntimeError:
            static_cast<void>(hipSetDevice(-1));
            throw std::runtime_error("HIP call failed");
        }
    }

    // Stands in for the caller's previous descriptor handle. Never dereferenced or destroyed.
    char sentinelStorage;
    template <typename T>
    T sentinel()
    {
        return reinterpret_cast<T>(&sentinelStorage);
    }

    constexpr int32_t mMode = 'm';
    constexpr int32_t nMode = 'n';
    constexpr int32_t kMode = 'k';
    constexpr int32_t pMode = 'p';
} // namespace

class ApiExceptionTest : public ::testing::Test
{
protected:
    void SetUp() override
    {
        ASSERT_EQ(hiptensorCreate(&mHandle), HIPTENSOR_STATUS_SUCCESS);

        int64_t mk[2] = {2, 4};
        int64_t kn[2] = {4, 3};
        int64_t np[2] = {3, 5};
        int64_t mp[2] = {2, 5};
        for(auto const& [desc, lengths] : {std::tuple{&mMK, mk},
                                           std::tuple{&mKN, kn},
                                           std::tuple{&mNP, np},
                                           std::tuple{&mMP, mp}})
        {
            ASSERT_EQ(hiptensorCreateTensorDescriptor(
                          mHandle, desc, 2, lengths, nullptr, HIPTENSOR_R_32F, 0),
                      HIPTENSOR_STATUS_SUCCESS);
        }

        ASSERT_EQ(hiptensorLoggerSetCallback(throwingCallback), HIPTENSOR_STATUS_SUCCESS);
        ASSERT_EQ(hiptensorLoggerSetLevel(HIPTENSOR_LOG_LEVEL_API_TRACE), HIPTENSOR_STATUS_SUCCESS);
    }

    void TearDown() override
    {
        // Disarm first: the logger calls below go through the callback too.
        gThrow = Throw::Nothing;
        hiptensorLoggerSetCallback(nullptr);
        hiptensorLoggerSetMask(HIPTENSOR_LOG_LEVEL_OFF);

        for(auto desc : {mMK, mKN, mNP, mMP})
        {
            if(desc != nullptr)
            {
                hiptensorDestroyTensorDescriptor(desc);
            }
        }
        if(mHandle != nullptr)
        {
            hiptensorDestroy(mHandle);
        }
    }

    // Creates an {m,k} tensor descriptor in *desc.
    hiptensorStatus_t createTensorDescriptor(hiptensorTensorDescriptor_t* desc)
    {
        int64_t lengths[2] = {2, 4};
        return hiptensorCreateTensorDescriptor(
            mHandle, desc, 2, lengths, nullptr, HIPTENSOR_R_32F, 0);
    }

    hiptensorHandle_t           mHandle{};
    hiptensorTensorDescriptor_t mMK{};
    hiptensorTensorDescriptor_t mKN{};
    hiptensorTensorDescriptor_t mNP{};
    hiptensorTensorDescriptor_t mMP{};
};

TEST_F(ApiExceptionTest, StandardExceptionIsInternalError)
{
    auto desc = sentinel<hiptensorTensorDescriptor_t>();

    gThrow      = Throw::RuntimeError;
    auto status = createTensorDescriptor(&desc);
    gThrow      = Throw::Nothing;

    EXPECT_EQ(status, HIPTENSOR_STATUS_INTERNAL_ERROR);
    EXPECT_EQ(desc, sentinel<hiptensorTensorDescriptor_t>());

    // The library is usable afterwards.
    desc = nullptr;
    ASSERT_EQ(createTensorDescriptor(&desc), HIPTENSOR_STATUS_SUCCESS);
    EXPECT_NE(desc, nullptr);
    hiptensorDestroyTensorDescriptor(desc);
}

TEST_F(ApiExceptionTest, BadAllocIsAllocFailed)
{
    auto desc = sentinel<hiptensorTensorDescriptor_t>();

    gThrow      = Throw::BadAlloc;
    auto status = createTensorDescriptor(&desc);
    gThrow      = Throw::Nothing;

    EXPECT_EQ(status, HIPTENSOR_STATUS_ALLOC_FAILED);
    EXPECT_EQ(desc, sentinel<hiptensorTensorDescriptor_t>());
}

TEST_F(ApiExceptionTest, NonStandardExceptionIsInternalError)
{
    hiptensorHandle_t handle = nullptr;

    gThrow      = Throw::NonStandard;
    auto status = hiptensorCreate(&handle);
    gThrow      = Throw::Nothing;

    EXPECT_EQ(status, HIPTENSOR_STATUS_INTERNAL_ERROR);
    EXPECT_EQ(handle, nullptr);
}

// Functions that don't return a status report failure through their own return value.
TEST_F(ApiExceptionTest, NonStatusFunctions)
{
    gThrow       = Throw::RuntimeError;
    auto version = hiptensorGetHiprtVersion();
    auto name    = hiptensorGetErrorString(HIPTENSOR_STATUS_ALLOC_FAILED);
    gThrow       = Throw::Nothing;

    EXPECT_EQ(version, -1);
    ASSERT_NE(name, nullptr);
    EXPECT_STREQ(name, "HIPTENSOR_STATUS_ALLOC_FAILED");
}

// hiptensorCreateContractionTrinary traces the descriptor it has created: the exception comes
// after the descriptor is stored in the output argument, which must be restored.
TEST_F(ApiExceptionTest, CreateFailingAfterAllocationLeavesOutputUnchanged)
{
    int32_t modesMK[2] = {mMode, kMode};
    int32_t modesKN[2] = {kMode, nMode};
    int32_t modesNP[2] = {nMode, pMode};
    int32_t modesMP[2] = {mMode, pMode};

    auto desc = sentinel<hiptensorOperationDescriptor_t>();

    gThrow      = Throw::RuntimeError;
    auto status = hiptensorCreateContractionTrinary(mHandle,
                                                    &desc,
                                                    mMK,
                                                    modesMK,
                                                    HIPTENSOR_OP_IDENTITY,
                                                    mKN,
                                                    modesKN,
                                                    HIPTENSOR_OP_IDENTITY,
                                                    mNP,
                                                    modesNP,
                                                    HIPTENSOR_OP_IDENTITY,
                                                    mMP,
                                                    modesMP,
                                                    HIPTENSOR_OP_IDENTITY,
                                                    mMP,
                                                    modesMP,
                                                    HIPTENSOR_COMPUTE_DESC_32F);
    gThrow      = Throw::Nothing;

    // Only a device without matrix cores for the compute type skips; any other status, NOT_SUPPORTED
    // included, fails the test.
    if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
    {
        GTEST_SKIP() << "The device has no matrix cores for FP32 contractions";
    }
    EXPECT_EQ(status, HIPTENSOR_STATUS_INTERNAL_ERROR);
    EXPECT_EQ(desc, sentinel<hiptensorOperationDescriptor_t>());
}

namespace
{
    using hiptensor_test::ApiObjects;
    using hiptensor_test::DeviceBuffer;
    using hiptensor_test::packedStrides;

    // The extents of modes m, n, k and p.
    constexpr int64_t M = 2;
    constexpr int64_t N = 3;
    constexpr int64_t K = 4;
    constexpr int64_t P = 5;

    // D's value before an execute function that must not write it.
    constexpr float kUnwritten = -7.0f;

    // Small integers, so that every result is exact.
    std::vector<float> values(int64_t count, int first)
    {
        std::vector<float> v(count);
        for(int64_t i = 0; i < count; i++)
        {
            v[i] = static_cast<float>((first + i) % 5 - 2);
        }
        return v;
    }

    // A packed FP32 tensor of extents `lens`, column-major.
    hiptensorTensorDescriptor_t tensor(ApiObjects& api, std::vector<int64_t> const& lens)
    {
        return api.tensor(lens, packedStrides(lens), HIPTENSOR_R_32F);
    }

    // A device buffer of at least one byte for a workspace of `size` bytes.
    std::vector<char> workspace(uint64_t size)
    {
        return std::vector<char>(std::max<uint64_t>(size, 1));
    }
} // namespace

class ApiExceptionExecuteTest : public ApiExceptionTest
{
protected:
    // The API traces the exceptions are thrown from are those of the CK backend's execute paths.
    hiptensor_test::ScopedBackend mBackend{"ck"};

    // Calls `run`, an execute function writing `out`, with the logger callback throwing `kind`:
    // it must return `status` without writing `out`. Then calls it without the exception: it
    // must give `expected`.
    void checkExecute(std::function<hiptensorStatus_t()> const& run,
                      DeviceBuffer<float>&                      out,
                      std::vector<float> const&                 expected,
                      Throw                                     kind = Throw::RuntimeError,
                      hiptensorStatus_t status = HIPTENSOR_STATUS_INTERNAL_ERROR)
    {
        std::vector<float> const unwritten(expected.size(), kUnwritten);
        out.write(unwritten);

        gThrow           = kind;
        auto const first = run();
        gThrow           = Throw::Nothing;
        EXPECT_EQ(first, status);
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_EQ(out.read(), unwritten) << "the output was written";
        EXPECT_EQ(hipPeekAtLastError(), hipSuccess) << "a HIP error was left behind";

        // The library is usable afterwards.
        ASSERT_EQ(run(), HIPTENSOR_STATUS_SUCCESS);
        EXPECT_EQ(out.read(), expected);
    }

    // Creates the plan of `op` within `workspaceLimit`. Sets *created to false only on a device
    // without kernels for the operation (ARCH_MISMATCH); any other failure fails the test.
    void createPlan(ApiObjects&                    api,
                    hiptensorOperationDescriptor_t op,
                    hiptensorPlan_t&               plan,
                    bool*                          created,
                    uint64_t                       workspaceLimit = 0)
    {
        auto const status = api.plan(op, plan, workspaceLimit);
        *created          = status != HIPTENSOR_STATUS_ARCH_MISMATCH;
        if(*created)
        {
            ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
        }
    }
};

// B[n, m] = alpha * A[m, n]
TEST_F(ApiExceptionExecuteTest, Permute)
{
    ApiObjects                     api;
    int32_t const                  modesA[] = {mMode, nMode};
    int32_t const                  modesB[] = {nMode, mMode};
    auto                           descA    = tensor(api, {M, N});
    auto                           descB    = tensor(api, {N, M});
    hiptensorOperationDescriptor_t op       = nullptr;
    ASSERT_EQ(hiptensorCreatePermutation(api.handle,
                                         &op,
                                         descA,
                                         modesA,
                                         HIPTENSOR_OP_IDENTITY,
                                         descB,
                                         modesB,
                                         HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    api.keep(op);
    hiptensorPlan_t plan    = nullptr;
    bool            created = false;
    ASSERT_NO_FATAL_FAILURE(createPlan(api, op, plan, &created));
    if(!created)
    {
        GTEST_SKIP() << "The device has no permutation kernel";
    }

    auto const          a = values(M * N, 0);
    DeviceBuffer<float> deviceA(a);
    DeviceBuffer<float> deviceB{std::vector<float>(N * M)};
    std::vector<float>  expected(N * M);
    for(int64_t m = 0; m < M; m++)
    {
        for(int64_t n = 0; n < N; n++)
        {
            expected[n + N * m] = 2.0f * a[m + M * n];
        }
    }

    float const alpha = 2.0f;
    checkExecute(
        [&]() { return hiptensorPermute(api.handle, plan, &alpha, deviceA.ptr, deviceB.ptr, 0); },
        deviceB,
        expected);
}

// The exception comes with a failed HIP call: the execute function returns its status and
// leaves no HIP error behind for the next call to fail on.
TEST_F(ApiExceptionExecuteTest, HipErrorIsCleared)
{
    ApiObjects                     api;
    int32_t const                  modesA[] = {mMode, nMode};
    int32_t const                  modesB[] = {nMode, mMode};
    auto                           descA    = tensor(api, {M, N});
    auto                           descB    = tensor(api, {N, M});
    hiptensorOperationDescriptor_t op       = nullptr;
    ASSERT_EQ(hiptensorCreatePermutation(api.handle,
                                         &op,
                                         descA,
                                         modesA,
                                         HIPTENSOR_OP_IDENTITY,
                                         descB,
                                         modesB,
                                         HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    api.keep(op);
    hiptensorPlan_t plan    = nullptr;
    bool            created = false;
    ASSERT_NO_FATAL_FAILURE(createPlan(api, op, plan, &created));
    if(!created)
    {
        GTEST_SKIP() << "The device has no permutation kernel";
    }

    auto const          a = values(M * N, 1);
    DeviceBuffer<float> deviceA(a);
    DeviceBuffer<float> deviceB{std::vector<float>(N * M)};
    std::vector<float>  expected(N * M);
    for(int64_t m = 0; m < M; m++)
    {
        for(int64_t n = 0; n < N; n++)
        {
            expected[n + N * m] = a[m + M * n];
        }
    }

    float const alpha = 1.0f;
    checkExecute(
        [&]() { return hiptensorPermute(api.handle, plan, &alpha, deviceA.ptr, deviceB.ptr, 0); },
        deviceB,
        expected,
        Throw::HipErrorThenRuntimeError);
}

// D[m, n] = alpha * A[m, n] + gamma * C[m, n]
TEST_F(ApiExceptionExecuteTest, ElementwiseBinary)
{
    ApiObjects                     api;
    int32_t const                  modes[] = {mMode, nMode};
    auto                           desc    = tensor(api, {M, N});
    hiptensorOperationDescriptor_t op      = nullptr;
    ASSERT_EQ(hiptensorCreateElementwiseBinary(api.handle,
                                               &op,
                                               desc,
                                               modes,
                                               HIPTENSOR_OP_IDENTITY,
                                               desc,
                                               modes,
                                               HIPTENSOR_OP_IDENTITY,
                                               desc,
                                               modes,
                                               HIPTENSOR_OP_ADD,
                                               HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    api.keep(op);
    hiptensorPlan_t plan    = nullptr;
    bool            created = false;
    ASSERT_NO_FATAL_FAILURE(createPlan(api, op, plan, &created));
    if(!created)
    {
        GTEST_SKIP() << "The device has no elementwise binary kernel";
    }

    auto const          a = values(M * N, 0);
    auto const          c = values(M * N, 2);
    DeviceBuffer<float> deviceA(a);
    DeviceBuffer<float> deviceC(c);
    DeviceBuffer<float> deviceD{std::vector<float>(M * N)};
    std::vector<float>  expected(M * N);
    for(int64_t i = 0; i < M * N; i++)
    {
        expected[i] = 2.0f * a[i] + c[i];
    }

    float const alpha = 2.0f, gamma = 1.0f;
    checkExecute(
        [&]() {
            return hiptensorElementwiseBinaryExecute(
                api.handle, plan, &alpha, deviceA.ptr, &gamma, deviceC.ptr, deviceD.ptr, 0);
        },
        deviceD,
        expected);
}

// D[m, n] = (alpha * A[m, n] + beta * B[m, n]) + gamma * C[m, n]
TEST_F(ApiExceptionExecuteTest, ElementwiseTrinary)
{
    ApiObjects                     api;
    int32_t const                  modes[] = {mMode, nMode};
    auto                           desc    = tensor(api, {M, N});
    hiptensorOperationDescriptor_t op      = nullptr;
    ASSERT_EQ(hiptensorCreateElementwiseTrinary(api.handle,
                                                &op,
                                                desc,
                                                modes,
                                                HIPTENSOR_OP_IDENTITY,
                                                desc,
                                                modes,
                                                HIPTENSOR_OP_IDENTITY,
                                                desc,
                                                modes,
                                                HIPTENSOR_OP_IDENTITY,
                                                desc,
                                                modes,
                                                HIPTENSOR_OP_ADD,
                                                HIPTENSOR_OP_ADD,
                                                HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    api.keep(op);
    hiptensorPlan_t plan    = nullptr;
    bool            created = false;
    ASSERT_NO_FATAL_FAILURE(createPlan(api, op, plan, &created));
    if(!created)
    {
        GTEST_SKIP() << "The device has no elementwise trinary kernel";
    }

    auto const          a = values(M * N, 0);
    auto const          b = values(M * N, 1);
    auto const          c = values(M * N, 3);
    DeviceBuffer<float> deviceA(a);
    DeviceBuffer<float> deviceB(b);
    DeviceBuffer<float> deviceC(c);
    DeviceBuffer<float> deviceD{std::vector<float>(M * N)};
    std::vector<float>  expected(M * N);
    for(int64_t i = 0; i < M * N; i++)
    {
        expected[i] = 2.0f * a[i] + b[i] + c[i];
    }

    float const alpha = 2.0f, beta = 1.0f, gamma = 1.0f;
    checkExecute(
        [&]() {
            return hiptensorElementwiseTrinaryExecute(api.handle,
                                                      plan,
                                                      &alpha,
                                                      deviceA.ptr,
                                                      &beta,
                                                      deviceB.ptr,
                                                      &gamma,
                                                      deviceC.ptr,
                                                      deviceD.ptr,
                                                      0);
        },
        deviceD,
        expected);
}

// D[m] = alpha * sum over n of A[m, n] + beta * C[m]
TEST_F(ApiExceptionExecuteTest, Reduce)
{
    ApiObjects                     api;
    int32_t const                  modesA[] = {mMode, nMode};
    int32_t const                  modesD[] = {mMode};
    auto                           descA    = tensor(api, {M, N});
    auto                           descD    = tensor(api, {M});
    hiptensorOperationDescriptor_t op       = nullptr;
    ASSERT_EQ(hiptensorCreateReduction(api.handle,
                                       &op,
                                       descA,
                                       modesA,
                                       HIPTENSOR_OP_IDENTITY,
                                       descD,
                                       modesD,
                                       HIPTENSOR_OP_IDENTITY,
                                       descD,
                                       modesD,
                                       HIPTENSOR_OP_ADD,
                                       HIPTENSOR_COMPUTE_DESC_32F),
              HIPTENSOR_STATUS_SUCCESS);
    api.keep(op);
    uint64_t workspaceSize = 0;
    ASSERT_EQ(api.estimate(op, workspaceSize), HIPTENSOR_STATUS_SUCCESS);
    hiptensorPlan_t plan    = nullptr;
    bool            created = false;
    ASSERT_NO_FATAL_FAILURE(createPlan(api, op, plan, &created, workspaceSize));
    if(!created)
    {
        GTEST_SKIP() << "The device has no reduction kernel";
    }

    auto const          a = values(M * N, 0);
    auto const          c = values(M, 4);
    DeviceBuffer<float> deviceA(a);
    DeviceBuffer<float> deviceC(c);
    DeviceBuffer<float> deviceD{std::vector<float>(M)};
    DeviceBuffer<char>  deviceWorkspace(workspace(workspaceSize));
    std::vector<float>  expected(M);
    for(int64_t m = 0; m < M; m++)
    {
        float sum = 0.0f;
        for(int64_t n = 0; n < N; n++)
        {
            sum += a[m + M * n];
        }
        expected[m] = 2.0f * sum + c[m];
    }

    float const alpha = 2.0f, beta = 1.0f;
    checkExecute(
        [&]() {
            return hiptensorReduce(api.handle,
                                   plan,
                                   &alpha,
                                   deviceA.ptr,
                                   &beta,
                                   deviceC.ptr,
                                   deviceD.ptr,
                                   deviceWorkspace.ptr,
                                   workspaceSize,
                                   0);
        },
        deviceD,
        expected);
}

// D[m, n] = alpha * sum over k of A[m, k] * B[k, n] + beta * C[m, n]
TEST_F(ApiExceptionExecuteTest, Contract)
{
    ApiObjects                     api;
    int32_t const                  modesMK[] = {mMode, kMode};
    int32_t const                  modesKN[] = {kMode, nMode};
    int32_t const                  modesMN[] = {mMode, nMode};
    auto                           descA     = tensor(api, {M, K});
    auto                           descB     = tensor(api, {K, N});
    auto                           descD     = tensor(api, {M, N});
    hiptensorOperationDescriptor_t op        = nullptr;
    auto const                     status    = hiptensorCreateContraction(api.handle,
                                                   &op,
                                                   descA,
                                                   modesMK,
                                                   HIPTENSOR_OP_IDENTITY,
                                                   descB,
                                                   modesKN,
                                                   HIPTENSOR_OP_IDENTITY,
                                                   descD,
                                                   modesMN,
                                                   HIPTENSOR_OP_IDENTITY,
                                                   descD,
                                                   modesMN,
                                                   HIPTENSOR_COMPUTE_DESC_32F);
    api.keep(op);
    if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
    {
        GTEST_SKIP() << "The device has no matrix cores for FP32 contractions";
    }
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
    uint64_t workspaceSize = 0;
    ASSERT_EQ(api.estimate(op, workspaceSize), HIPTENSOR_STATUS_SUCCESS);
    hiptensorPlan_t plan    = nullptr;
    bool            created = false;
    ASSERT_NO_FATAL_FAILURE(createPlan(api, op, plan, &created, workspaceSize));
    if(!created)
    {
        GTEST_SKIP() << "The device has no contraction kernel";
    }

    auto const          a = values(M * K, 0);
    auto const          b = values(K * N, 1);
    auto const          c = values(M * N, 2);
    DeviceBuffer<float> deviceA(a);
    DeviceBuffer<float> deviceB(b);
    DeviceBuffer<float> deviceC(c);
    DeviceBuffer<float> deviceD{std::vector<float>(M * N)};
    DeviceBuffer<char>  deviceWorkspace(workspace(workspaceSize));
    std::vector<float>  expected(M * N);
    for(int64_t m = 0; m < M; m++)
    {
        for(int64_t n = 0; n < N; n++)
        {
            float sum = 0.0f;
            for(int64_t k = 0; k < K; k++)
            {
                sum += a[m + M * k] * b[k + K * n];
            }
            expected[m + M * n] = 2.0f * sum + c[m + M * n];
        }
    }

    float const alpha = 2.0f, beta = 1.0f;
    checkExecute(
        [&]() {
            return hiptensorContract(api.handle,
                                     plan,
                                     &alpha,
                                     deviceA.ptr,
                                     deviceB.ptr,
                                     &beta,
                                     deviceC.ptr,
                                     deviceD.ptr,
                                     deviceWorkspace.ptr,
                                     workspaceSize,
                                     0);
        },
        deviceD,
        expected);
}

// E[m, p] = alpha * sum over k and n of A[m, k] * B[k, n] * C[n, p] + beta * D[m, p]
TEST_F(ApiExceptionExecuteTest, ContractTrinary)
{
    ApiObjects                     api;
    int32_t const                  modesMK[] = {mMode, kMode};
    int32_t const                  modesKN[] = {kMode, nMode};
    int32_t const                  modesNP[] = {nMode, pMode};
    int32_t const                  modesMP[] = {mMode, pMode};
    auto                           descA     = tensor(api, {M, K});
    auto                           descB     = tensor(api, {K, N});
    auto                           descC     = tensor(api, {N, P});
    auto                           descE     = tensor(api, {M, P});
    hiptensorOperationDescriptor_t op        = nullptr;
    auto const                     status    = hiptensorCreateContractionTrinary(api.handle,
                                                          &op,
                                                          descA,
                                                          modesMK,
                                                          HIPTENSOR_OP_IDENTITY,
                                                          descB,
                                                          modesKN,
                                                          HIPTENSOR_OP_IDENTITY,
                                                          descC,
                                                          modesNP,
                                                          HIPTENSOR_OP_IDENTITY,
                                                          descE,
                                                          modesMP,
                                                          HIPTENSOR_OP_IDENTITY,
                                                          descE,
                                                          modesMP,
                                                          HIPTENSOR_COMPUTE_DESC_32F);
    api.keep(op);
    if(status == HIPTENSOR_STATUS_ARCH_MISMATCH)
    {
        GTEST_SKIP() << "The device has no matrix cores for FP32 contractions";
    }
    ASSERT_EQ(status, HIPTENSOR_STATUS_SUCCESS);
    uint64_t workspaceSize = 0;
    ASSERT_EQ(api.estimate(op, workspaceSize), HIPTENSOR_STATUS_SUCCESS);
    hiptensorPlan_t plan    = nullptr;
    bool            created = false;
    ASSERT_NO_FATAL_FAILURE(createPlan(api, op, plan, &created, workspaceSize));
    if(!created)
    {
        GTEST_SKIP() << "The device has no contraction kernel";
    }

    auto const          a = values(M * K, 0);
    auto const          b = values(K * N, 1);
    auto const          c = values(N * P, 2);
    auto const          d = values(M * P, 3);
    DeviceBuffer<float> deviceA(a);
    DeviceBuffer<float> deviceB(b);
    DeviceBuffer<float> deviceC(c);
    DeviceBuffer<float> deviceD(d);
    DeviceBuffer<float> deviceE{std::vector<float>(M * P)};
    DeviceBuffer<char>  deviceWorkspace(workspace(workspaceSize));
    std::vector<float>  expected(M * P);
    for(int64_t m = 0; m < M; m++)
    {
        for(int64_t p = 0; p < P; p++)
        {
            float sum = 0.0f;
            for(int64_t k = 0; k < K; k++)
            {
                for(int64_t n = 0; n < N; n++)
                {
                    sum += a[m + M * k] * b[k + K * n] * c[n + N * p];
                }
            }
            expected[m + M * p] = 2.0f * sum + d[m + M * p];
        }
    }

    float const alpha = 2.0f, beta = 1.0f;
    checkExecute(
        [&]() {
            return hiptensorContractTrinary(api.handle,
                                            plan,
                                            &alpha,
                                            deviceA.ptr,
                                            deviceB.ptr,
                                            deviceC.ptr,
                                            &beta,
                                            deviceD.ptr,
                                            deviceE.ptr,
                                            deviceWorkspace.ptr,
                                            workspaceSize,
                                            0);
        },
        deviceE,
        expected);
}
