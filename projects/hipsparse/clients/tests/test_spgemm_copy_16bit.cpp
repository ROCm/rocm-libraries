/*! \file */
/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights Reserved.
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
 * ************************************************************************ */

// AISPARSE-1050: hipsparseSpGEMM_copy with HIP_R_16F / HIP_R_16BF data and compute type
// reads beta in the pointer mode of the handle and gives the f16/bf16 Axpby float scalars.

#include "hipsparse.h"

#include "hipsparse-bfloat16.h"
#include "hipsparse-float16.h"

#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

#include <chrono>
#include <cstdint>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

namespace
{
    struct hip_free
    {
        void operator()(void* p) const
        {
            (void)hipFree(p);
        }
    };
    using device_ptr = std::unique_ptr<void, hip_free>;

    device_ptr device_alloc(size_t bytes)
    {
        void* p = nullptr;
        return device_ptr(hipMalloc(&p, bytes == 0 ? 1 : bytes) == hipSuccess ? p : nullptr);
    }

    template <typename T>
    device_ptr device_copy(const std::vector<T>& h)
    {
        device_ptr d = device_alloc(sizeof(T) * h.size());
        if(d
           && hipMemcpy(d.get(), h.data(), sizeof(T) * h.size(), hipMemcpyHostToDevice)
                  != hipSuccess)
            d.reset();
        return d;
    }

    float to_float(hipsparseFloat16 v)
    {
        return hipsparseFloat16::float16_to_float(v);
    }
    float to_float(hipsparseBfloat16 v)
    {
        return hipsparseBfloat16::bfloat16_to_float(v);
    }

    void delay_stream(void*)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }

    // A = B = diag(1, 2), alpha = 2, C pre-filled with 1 and beta = 0.5:
    // C' = 2 * diag(1, 4) + 0.5 * C = diag(2.5, 8.5), exact in 16 bits.
    // In device pointer mode, beta only becomes 0.5 in stream order, after a delay: a host
    // read of beta at call time sees 0 and gives diag(2, 8).
    template <typename T>
    void check_spgemm_copy(hipDataType type, hipsparsePointerMode_t mode)
    {
        hipStream_t stream = nullptr;
        ASSERT_EQ(hipStreamCreate(&stream), hipSuccess);
        std::unique_ptr<std::remove_pointer_t<hipStream_t>, decltype(&hipStreamDestroy)>
            stream_guard(stream, &hipStreamDestroy);

        hipsparseHandle_t handle = nullptr;
        ASSERT_EQ(hipsparseCreate(&handle), HIPSPARSE_STATUS_SUCCESS);
        std::unique_ptr<std::remove_pointer_t<hipsparseHandle_t>, decltype(&hipsparseDestroy)>
            handle_guard(handle, &hipsparseDestroy);
        ASSERT_EQ(hipsparseSetPointerMode(handle, mode), HIPSPARSE_STATUS_SUCCESS);
        ASSERT_EQ(hipsparseSetStream(handle, stream), HIPSPARSE_STATUS_SUCCESS);

        const device_ptr dptr = device_copy(std::vector<int32_t>{0, 1, 2});
        const device_ptr dind = device_copy(std::vector<int32_t>{0, 1});
        const device_ptr dval = device_copy(std::vector<T>{T(1.0f), T(2.0f)});
        ASSERT_TRUE(dptr && dind && dval);

        hipsparseSpMatDescr_t A = nullptr, C = nullptr;
        ASSERT_EQ(hipsparseCreateCsr(&A,
                                     2,
                                     2,
                                     2,
                                     dptr.get(),
                                     dind.get(),
                                     dval.get(),
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_BASE_ZERO,
                                     type),
                  HIPSPARSE_STATUS_SUCCESS);
        std::unique_ptr<std::remove_pointer_t<hipsparseSpMatDescr_t>,
                        decltype(&hipsparseDestroySpMat)>
            A_guard(A, &hipsparseDestroySpMat);
        ASSERT_EQ(hipsparseCreateCsr(&C,
                                     2,
                                     2,
                                     0,
                                     nullptr,
                                     nullptr,
                                     nullptr,
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_32I,
                                     HIPSPARSE_INDEX_BASE_ZERO,
                                     type),
                  HIPSPARSE_STATUS_SUCCESS);
        std::unique_ptr<std::remove_pointer_t<hipsparseSpMatDescr_t>,
                        decltype(&hipsparseDestroySpMat)>
            C_guard(C, &hipsparseDestroySpMat);

        const std::vector<T> scalars{T(2.0f), T(0.5f)};
        const device_ptr     dscalars = device_copy(scalars);
        ASSERT_TRUE(dscalars);
        const T* alpha = (mode == HIPSPARSE_POINTER_MODE_HOST)
                             ? &scalars[0]
                             : static_cast<const T*>(dscalars.get());
        const T* beta  = alpha + 1;

        hipsparseSpGEMMDescr_t descr = nullptr;
        ASSERT_EQ(hipsparseSpGEMM_createDescr(&descr), HIPSPARSE_STATUS_SUCCESS);
        std::unique_ptr<std::remove_pointer_t<hipsparseSpGEMMDescr_t>,
                        decltype(&hipsparseSpGEMM_destroyDescr)>
            descr_guard(descr, &hipsparseSpGEMM_destroyDescr);

        const auto op    = HIPSPARSE_OPERATION_NON_TRANSPOSE;
        const auto alg   = HIPSPARSE_SPGEMM_DEFAULT;
        size_t     size1 = 0, size2 = 0;
        ASSERT_EQ(hipsparseSpGEMM_workEstimation(
                      handle, op, op, alpha, A, A, beta, C, type, alg, descr, &size1, nullptr),
                  HIPSPARSE_STATUS_SUCCESS);
        const device_ptr buffer1 = device_alloc(size1);
        ASSERT_TRUE(buffer1);
        ASSERT_EQ(
            hipsparseSpGEMM_workEstimation(
                handle, op, op, alpha, A, A, beta, C, type, alg, descr, &size1, buffer1.get()),
            HIPSPARSE_STATUS_SUCCESS);
        ASSERT_EQ(hipsparseSpGEMM_compute(
                      handle, op, op, alpha, A, A, beta, C, type, alg, descr, &size2, nullptr),
                  HIPSPARSE_STATUS_SUCCESS);
        const device_ptr buffer2 = device_alloc(size2);
        ASSERT_TRUE(buffer2);
        ASSERT_EQ(
            hipsparseSpGEMM_compute(
                handle, op, op, alpha, A, A, beta, C, type, alg, descr, &size2, buffer2.get()),
            HIPSPARSE_STATUS_SUCCESS);

        int64_t rows = 0, cols = 0, nnz = 0;
        ASSERT_EQ(hipsparseSpMatGetSize(C, &rows, &cols, &nnz), HIPSPARSE_STATUS_SUCCESS);
        ASSERT_EQ(nnz, 2);
        const device_ptr cptr = device_alloc(sizeof(int32_t) * 3);
        const device_ptr cind = device_alloc(sizeof(int32_t) * 2);
        const device_ptr cval = device_copy(std::vector<T>{T(1.0f), T(1.0f)});
        ASSERT_TRUE(cptr && cind && cval);
        ASSERT_EQ(hipsparseCsrSetPointers(C, cptr.get(), cind.get(), cval.get()),
                  HIPSPARSE_STATUS_SUCCESS);

        if(mode == HIPSPARSE_POINTER_MODE_DEVICE)
        {
            static const T zero(0.0f), late_beta(0.5f);
            T*             dbeta = static_cast<T*>(dscalars.get()) + 1;
            ASSERT_EQ(hipMemcpy(dbeta, &zero, sizeof(T), hipMemcpyHostToDevice), hipSuccess);
            ASSERT_EQ(hipLaunchHostFunc(stream, delay_stream, nullptr), hipSuccess);
            ASSERT_EQ(hipMemcpyAsync(dbeta, &late_beta, sizeof(T), hipMemcpyHostToDevice, stream),
                      hipSuccess);
        }
        ASSERT_EQ(hipsparseSpGEMM_copy(handle, op, op, alpha, A, A, beta, C, type, alg, descr),
                  HIPSPARSE_STATUS_SUCCESS);
        ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
        std::vector<T> result(2);
        ASSERT_EQ(hipMemcpy(result.data(), cval.get(), sizeof(T) * 2, hipMemcpyDeviceToHost),
                  hipSuccess);
        EXPECT_EQ(to_float(result[0]), 2.5f);
        EXPECT_EQ(to_float(result[1]), 8.5f);
    }
}

// The pre_checkin prefix is the name CI selects: TheRock matches pre_checkin/* and Jenkins
// matches *checkin*.
class spgemm_copy_16bit : public testing::TestWithParam<int>
{
};

TEST_P(spgemm_copy_16bit, f16_and_bf16_in_host_and_device_pointer_mode)
{
    for(const auto mode : {HIPSPARSE_POINTER_MODE_HOST, HIPSPARSE_POINTER_MODE_DEVICE})
    {
        SCOPED_TRACE(mode == HIPSPARSE_POINTER_MODE_HOST ? "host pointer mode"
                                                         : "device pointer mode");
        {
            SCOPED_TRACE("f16");
            check_spgemm_copy<hipsparseFloat16>(HIP_R_16F, mode);
        }
        {
            SCOPED_TRACE("bf16");
            check_spgemm_copy<hipsparseBfloat16>(HIP_R_16BF, mode);
        }
    }
}

INSTANTIATE_TEST_SUITE_P(pre_checkin, spgemm_copy_16bit, testing::Values(0));
