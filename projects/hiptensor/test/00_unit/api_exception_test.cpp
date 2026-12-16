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
// the library calls from inside its API functions. No kernel is launched.

#include <cstring>
#include <new>
#include <stdexcept>
#include <tuple>

#include <gtest/gtest.h>
#include <hiptensor/hiptensor.h>

namespace
{
    enum class Throw
    {
        Nothing,
        RuntimeError,
        BadAlloc,
        NonStandard,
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
