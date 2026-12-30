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

#include "hipsparse_local_dnvec.hpp"
#include "hipsparse_local_handle.hpp"
#include "hipsparse_local_spmat.hpp"
#include "hipsparse_test_unique_ptr.hpp"
#include "utility.hpp"

#include <algorithm>
#include <gtest/gtest.h>
#include <vector>

// CI selects these tests by the pre_checkin prefix.

using namespace hipsparse_test;

namespace
{
    constexpr hipsparseOperation_t op_n  = HIPSPARSE_OPERATION_NON_TRANSPOSE;
    constexpr hipsparseIndexType_t idx32 = HIPSPARSE_INDEX_32I;
    constexpr hipsparseIndexBase_t base0 = HIPSPARSE_INDEX_BASE_ZERO;

    template <typename T>
    hipsparse_unique_ptr make_device(const std::vector<T>& host)
    {
        hipsparse_unique_ptr ptr{device_malloc(sizeof(T) * host.size()), device_free};
        CHECK_HIP_ERROR(
            hipMemcpy(ptr.get(), host.data(), sizeof(T) * host.size(), hipMemcpyHostToDevice));
        return ptr;
    }

    // y = A * x with A = diag(1, 2, 3) and x = 1, so y must be 1 2 3.
    struct problem
    {
        hipsparseLocalHandle_t handle;

        hipsparse_unique_ptr csr_ptr = make_device(std::vector<int>{0, 1, 2, 3});
        hipsparse_unique_ptr ind     = make_device(std::vector<int>{0, 1, 2});
        hipsparse_unique_ptr val     = make_device(std::vector<float>{1, 2, 3});
        hipsparse_unique_ptr vec_x   = make_device(std::vector<float>{1, 1, 1});
        hipsparse_unique_ptr vec_y   = make_device(std::vector<float>{0, 0, 0});

        hipsparseLocalDnVec x;
        hipsparseLocalDnVec y;

        float alpha = 1.0f;
        float beta  = 0.0f;

        problem()
            : x(3, vec_x.get(), HIP_R_32F)
            , y(3, vec_y.get(), HIP_R_32F)
        {
        }

        hipsparseStatus_t buffer_size(hipsparseSpMatDescr_t A, hipsparseSpMVAlg_t alg, size_t* size)
        {
            return hipsparseSpMV_bufferSize(
                handle, op_n, &alpha, A, x, &beta, y, HIP_R_32F, alg, size);
        }

        hipsparseStatus_t preprocess(hipsparseSpMatDescr_t A, hipsparseSpMVAlg_t alg, void* buffer)
        {
            return hipsparseSpMV_preprocess(
                handle, op_n, &alpha, A, x, &beta, y, HIP_R_32F, alg, buffer);
        }

        void spmv(hipsparseSpMatDescr_t A, hipsparseSpMVAlg_t alg, void* buffer)
        {
            CHECK_HIP_ERROR(hipMemset(vec_y.get(), 0, sizeof(float) * 3));
            ASSERT_EQ(hipsparseSpMV(handle, op_n, &alpha, A, x, &beta, y, HIP_R_32F, alg, buffer),
                      HIPSPARSE_STATUS_SUCCESS);

            std::vector<float> host_y(3);
            CHECK_HIP_ERROR(
                hipMemcpy(host_y.data(), vec_y.get(), sizeof(float) * 3, hipMemcpyDeviceToHost));
            EXPECT_EQ(host_y, (std::vector<float>{1, 2, 3}));
        }

        void run(hipsparseSpMatDescr_t A, hipsparseSpMVAlg_t alg, bool with_preprocess)
        {
            size_t size = 0;
            ASSERT_EQ(buffer_size(A, alg, &size), HIPSPARSE_STATUS_SUCCESS);

            hipsparse_unique_ptr buffer{device_malloc(std::max<size_t>(size, 256)), device_free};
            ASSERT_NE(buffer.get(), nullptr);

            if(with_preprocess)
            {
                ASSERT_EQ(preprocess(A, alg, buffer.get()), HIPSPARSE_STATUS_SUCCESS);
            }

            ASSERT_NO_FATAL_FAILURE(spmv(A, alg, buffer.get()));
            ASSERT_NO_FATAL_FAILURE(spmv(A, alg, buffer.get()));
            if(size == 0)
            {
                ASSERT_NO_FATAL_FAILURE(spmv(A, alg, nullptr));
            }
            ASSERT_NO_FATAL_FAILURE(spmv(A, alg, buffer.get()));
        }
    };

    const hipsparseSpMVAlg_t csr_algs[]
        = {HIPSPARSE_SPMV_ALG_DEFAULT, HIPSPARSE_SPMV_CSR_ALG1, HIPSPARSE_SPMV_CSR_ALG2};
    const hipsparseSpMVAlg_t coo_algs[]
        = {HIPSPARSE_SPMV_ALG_DEFAULT, HIPSPARSE_SPMV_COO_ALG1, HIPSPARSE_SPMV_COO_ALG2};
}

class spmv_zero_buffer : public testing::TestWithParam<bool>
{
};

TEST_P(spmv_zero_buffer, csr)
{
    for(hipsparseSpMVAlg_t alg : csr_algs)
    {
        SCOPED_TRACE(testing::Message() << "hipsparseSpMVAlg_t " << static_cast<int>(alg));
        problem           p;
        hipsparseLocalCsr A(
            3, 3, 3, p.csr_ptr.get(), p.ind.get(), p.val.get(), idx32, idx32, base0, HIP_R_32F);
        p.run(A, alg, GetParam());
    }
}

TEST_P(spmv_zero_buffer, coo)
{
    for(hipsparseSpMVAlg_t alg : coo_algs)
    {
        SCOPED_TRACE(testing::Message() << "hipsparseSpMVAlg_t " << static_cast<int>(alg));
        problem           p;
        hipsparseLocalCoo A(
            3, 3, 3, p.ind.get(), p.ind.get(), p.val.get(), idx32, base0, HIP_R_32F);
        p.run(A, alg, GetParam());
    }
}

INSTANTIATE_TEST_SUITE_P(pre_checkin,
                         spmv_zero_buffer,
                         testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                             return info.param ? "preprocess" : "no_preprocess";
                         });
