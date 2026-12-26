/* **************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *
 * 1. Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *
 * THIS SOFTWARE IS PROVIDED BY THE AUTHOR AND CONTRIBUTORS ``AS IS'' AND
 * ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE AUTHOR OR CONTRIBUTORS BE LIABLE
 * FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
 * DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS
 * OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
 * HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 * LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY
 * OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF
 * SUCH DAMAGE.
 * *************************************************************************/

/* GESVDJ_NOTRANSV, the entry point hipSOLVER's gesvdj calls, reports non-convergence as
   info = min(m,n) + 1. The sizes keep it on SYEVJ's blocked kernel, above the small-kernel switch. */

#include <algorithm>
#include <random>
#include <vector>

#include "common/misc/client_util.hpp"
#include "common/misc/clientcommon.hpp"
#include "common/misc/rocsolver.hpp"
#include "common/misc/rocsolver_test.hpp"

using namespace std;

namespace
{
/* Runs float gesvdj_notransv (bc = 0) or its strided-batched form (bc >= 1) with max_sweeps on
   random matrices, except those listed in diagonal, which have already converged. */
void notransv_info(rocblas_int m,
                   rocblas_int n,
                   rocblas_int bc,
                   const vector<rocblas_int>& diagonal,
                   rocblas_int max_sweeps,
                   vector<rocblas_int>& info)
{
    const rocblas_int nb = std::max(bc, 1), k = std::min(m, n);
    const rocblas_stride stA = rocblas_stride(m) * n, stU = rocblas_stride(m) * k,
                         stV = rocblas_stride(n) * k;
    vector<float> hA(size_t(stA) * nb);
    mt19937 gen(1);
    normal_distribution<float> dist;
    for(rocblas_int b = 0; b < nb; b++)
    {
        const bool diag = std::find(diagonal.begin(), diagonal.end(), b) != diagonal.end();
        for(rocblas_int j = 0; j < n; j++)
            for(rocblas_int i = 0; i < m; i++)
                hA[b * stA + i + size_t(j) * m] = diag ? (i == j ? float(k - i) : 0.0f) : dist(gen);
    }

    rocblas_local_handle handle;
    device_strided_batch_vector<float> dA(stA, 1, stA, nb);
    device_strided_batch_vector<float> dS(k, 1, k, nb);
    device_strided_batch_vector<float> dU(stU, 1, stU, nb);
    device_strided_batch_vector<float> dV(stV, 1, stV, nb);
    device_strided_batch_vector<float> dres(1, 1, 1, nb);
    device_strided_batch_vector<rocblas_int> dsweeps(1, 1, 1, nb);
    device_strided_batch_vector<rocblas_int> dinfo(1, 1, 1, nb);
    CHECK_HIP_ERROR(dA.memcheck());
    CHECK_HIP_ERROR(dS.memcheck());
    CHECK_HIP_ERROR(dU.memcheck());
    CHECK_HIP_ERROR(dV.memcheck());
    CHECK_HIP_ERROR(dres.memcheck());
    CHECK_HIP_ERROR(dsweeps.memcheck());
    CHECK_HIP_ERROR(dinfo.memcheck());
    CHECK_HIP_ERROR(hipMemcpy(dA.data(), hA.data(), sizeof(float) * hA.size(), hipMemcpyHostToDevice));

    EXPECT_ROCBLAS_STATUS(rocsolver_gesvdj_notransv(
                              bc > 0, handle, rocblas_svect_singular, rocblas_svect_singular, m, n,
                              dA.data(), m, stA, 0.0f, dres.data(), max_sweeps, dsweeps.data(),
                              dS.data(), k, dU.data(), m, stU, dV.data(), n, stV, dinfo.data(), nb),
                          rocblas_status_success);
    info.assign(nb, -1);
    CHECK_HIP_ERROR(
        hipMemcpy(info.data(), dinfo.data(), sizeof(rocblas_int) * nb, hipMemcpyDeviceToHost));
}
} // namespace

TEST(checkin_lapack, GESVDJ_NOTRANSV_non_convergence_info_is_min_m_n_plus_1)
{
    for(auto [m, n] : {pair{160, 128}, pair{128, 160}})
    {
        SCOPED_TRACE(testing::Message() << "m = " << m << ", n = " << n);
        vector<rocblas_int> info;
        ASSERT_NO_FATAL_FAILURE(notransv_info(m, n, 0, {}, 1, info));
        EXPECT_EQ(info[0], std::min(m, n) + 1);
        ASSERT_NO_FATAL_FAILURE(notransv_info(m, n, 0, {}, 100, info));
        EXPECT_EQ(info[0], 0);
    }
}

// Each matrix's info is mapped on its own: the already-diagonal one converges.
TEST(checkin_lapack, GESVDJ_NOTRANSV_strided_batched_non_convergence_info_is_min_m_n_plus_1)
{
    const rocblas_int m = 128, n = 128;
    vector<rocblas_int> info;
    ASSERT_NO_FATAL_FAILURE(notransv_info(m, n, 3, {1}, 1, info));
    EXPECT_EQ(info, (vector<rocblas_int>{n + 1, 0, n + 1}));
    ASSERT_NO_FATAL_FAILURE(notransv_info(m, n, 3, {1}, 100, info));
    EXPECT_EQ(info, (vector<rocblas_int>{0, 0, 0}));
}
