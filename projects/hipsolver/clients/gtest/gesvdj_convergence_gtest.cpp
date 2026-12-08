/* ************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
 * ies of the Software, and to permit persons to whom the Software is furnished
 * to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
 * PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
 * CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 *
 *
 * ************************************************************************ */

#include "hipsolver.h"
#include <gtest/gtest.h>
#include <hip/hip_runtime_api.h>

#include <algorithm>
#include <random>
#include <vector>

namespace
{
    // Releases the handle, the params and the device buffers on every exit path.
    struct gesvdj_resources
    {
        hipsolverHandle_t     handle = nullptr;
        hipsolverGesvdjInfo_t params = nullptr;
        std::vector<void*>    bufs;

        template <typename T>
        T* alloc(size_t count)
        {
            void* p = nullptr;
            if(hipMalloc(&p, sizeof(T) * std::max<size_t>(count, 1)) != hipSuccess)
                return nullptr;
            bufs.push_back(p);
            return static_cast<T*>(p);
        }
        ~gesvdj_resources()
        {
            for(void* p : bufs)
                (void)hipFree(p);
            if(params)
                (void)hipsolverDestroyGesvdjInfo(params);
            if(handle)
                (void)hipsolverDestroy(handle);
        }
    };

    /* Runs float gesvdj (bc = 0) or gesvdjBatched (bc >= 1) with max_sweeps on matrices that are
   random, except those listed in diagonal, which already have converged, and returns info. */
    void gesvdj_info(int                     m,
                     int                     n,
                     int                     bc,
                     const std::vector<int>& diagonal,
                     int                     max_sweeps,
                     std::vector<int>&       info_out)
    {
        gesvdj_resources r;
        ASSERT_EQ(hipsolverCreate(&r.handle), HIPSOLVER_STATUS_SUCCESS);
        ASSERT_EQ(hipsolverCreateGesvdjInfo(&r.params), HIPSOLVER_STATUS_SUCCESS);
        ASSERT_EQ(hipsolverXgesvdjSetMaxSweeps(r.params, max_sweeps), HIPSOLVER_STATUS_SUCCESS);

        const bool                      batched = bc > 0;
        const int                       nb = std::max(bc, 1), k = std::min(m, n);
        const int                       ucols = batched ? m : k, vcols = batched ? n : k;
        std::vector<float>              hA(size_t(m) * n * nb, 0.0f);
        std::mt19937                    gen(1);
        std::normal_distribution<float> dist;
        for(int b = 0; b < nb; b++)
        {
            const bool diag = std::find(diagonal.begin(), diagonal.end(), b) != diagonal.end();
            for(int j = 0; j < n; j++)
                for(int i = 0; i < m; i++)
                    hA[(size_t(b) * n + j) * m + i]
                        = diag ? (i == j ? float(k - i) : 0.0f) : dist(gen);
        }

        float* A    = r.alloc<float>(hA.size());
        float* S    = r.alloc<float>(size_t(k) * nb);
        float* U    = r.alloc<float>(size_t(m) * ucols * nb);
        float* V    = r.alloc<float>(size_t(n) * vcols * nb);
        int*   info = r.alloc<int>(nb);
        ASSERT_TRUE(A && S && U && V && info);
        ASSERT_EQ(hipMemcpy(A, hA.data(), sizeof(float) * hA.size(), hipMemcpyHostToDevice),
                  hipSuccess);

        const auto jobz  = HIPSOLVER_EIG_MODE_VECTOR;
        int        lwork = 0;
        if(batched)
            ASSERT_EQ(hipsolverSgesvdjBatched_bufferSize(
                          r.handle, jobz, m, n, A, m, S, U, m, V, n, &lwork, r.params, bc),
                      HIPSOLVER_STATUS_SUCCESS);
        else
            ASSERT_EQ(hipsolverSgesvdj_bufferSize(
                          r.handle, jobz, 1, m, n, A, m, S, U, m, V, n, &lwork, r.params),
                      HIPSOLVER_STATUS_SUCCESS);
        float* work = r.alloc<float>(std::max(lwork, 1));
        ASSERT_TRUE(work);
        if(batched)
            ASSERT_EQ(
                hipsolverSgesvdjBatched(
                    r.handle, jobz, m, n, A, m, S, U, m, V, n, work, lwork, info, r.params, bc),
                HIPSOLVER_STATUS_SUCCESS);
        else
            ASSERT_EQ(
                hipsolverSgesvdj(
                    r.handle, jobz, 1, m, n, A, m, S, U, m, V, n, work, lwork, info, r.params),
                HIPSOLVER_STATUS_SUCCESS);
        info_out.assign(nb, -1);
        ASSERT_EQ(hipMemcpy(info_out.data(), info, sizeof(int) * nb, hipMemcpyDeviceToHost),
                  hipSuccess);
    }
} // namespace

// gesvdj reports non-convergence as info = min(m,n) + 1, as cuSOLVER documents. The sizes keep
// rocSOLVER on its blocked Jacobi kernel, well above the small-kernel switch.
TEST(checkin_lapack, GESVDJ_non_convergence_info_is_min_m_n_plus_1)
{
    for(auto [m, n] : {std::pair{160, 128}, std::pair{128, 160}})
    {
        SCOPED_TRACE(testing::Message() << "m = " << m << ", n = " << n);
        std::vector<int> info;
        ASSERT_NO_FATAL_FAILURE(gesvdj_info(m, n, 0, {}, 1, info));
        EXPECT_EQ(info[0], std::min(m, n) + 1);
        ASSERT_NO_FATAL_FAILURE(gesvdj_info(m, n, 0, {}, 100, info));
        EXPECT_EQ(info[0], 0);
    }
}

#if defined(__HIP_PLATFORM_HCC__) || defined(__HIP_PLATFORM_AMD__)
// gesvdjBatched maps each matrix's info on its own: the already-diagonal one converges. AMD only:
// cuSOLVER's gesvdjBatched takes m, n <= 32, below rocSOLVER's small-kernel switch.
TEST(checkin_lapack, GESVDJ_batched_non_convergence_info_is_min_m_n_plus_1)
{
    const int        m = 128, n = 128;
    std::vector<int> info;
    ASSERT_NO_FATAL_FAILURE(gesvdj_info(m, n, 3, {1}, 1, info));
    EXPECT_EQ(info, (std::vector<int>{n + 1, 0, n + 1}));
    ASSERT_NO_FATAL_FAILURE(gesvdj_info(m, n, 3, {1}, 100, info));
    EXPECT_EQ(info, (std::vector<int>{0, 0, 0}));
}
#endif
