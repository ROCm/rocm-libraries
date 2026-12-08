/* **************************************************************************
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions are met:
 *
 * 1. Redistributions of source code must retain the above copyright notice,
 * this list of conditions and the following disclaimer.
 *
 * 2. Redistributions in binary form must reproduce the above copyright notice,
 * this list of conditions and the following disclaimer in the documentation
 * and/or other materials provided with the distribution.
 *
 * 3. Neither the name of the copyright holder nor the names of its
 * contributors may be used to endorse or promote products derived from this
 * software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
 * AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
 * ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
 * LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
 * CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
 * SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
 * INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
 * CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
 * ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 * POSSIBILITY OF SUCH DAMAGE.
 * *************************************************************************/

/* Regression tests for the SYEVJ convergence test and its info output.
 *
 * The shared syevj test harness only generates diagonally dominant matrices,
 * which cannot reach these paths; each case below is built explicitly. */

#include <limits>

#include "common/misc/client_util.hpp"
#include "common/misc/clientcommon.hpp"
#include "common/misc/rocsolver.hpp"
#include "common/misc/rocsolver_test.hpp"

using namespace std;

namespace
{
template <typename T>
using real_of = decltype(std::real(T{}));

template <typename T>
struct syevj_result
{
    vector<real_of<T>> W; // bc * n eigenvalues
    vector<T> V; // bc * n * n eigenvectors
    vector<real_of<T>> residual;
    vector<rocblas_int> n_sweeps;
    vector<rocblas_int> info;
};

/* Runs strided-batched syevj/heevj on bc column-major n-by-n matrices stored
   back to back in hA, with eigenvectors and ascending eigenvalues, into r. */
template <typename T>
void run_syevj(syevj_result<T>& r,
               rocblas_int n,
               const vector<T>& hA,
               rocblas_int bc = 1,
               rocblas_int max_sweeps = 100,
               rocblas_fill uplo = rocblas_fill_upper)
{
    using S = real_of<T>;
    const rocblas_stride stA = rocblas_stride(n) * n;
    rocblas_local_handle handle;

    device_strided_batch_vector<T> dA(stA, 1, stA, bc);
    device_strided_batch_vector<S> dW(n, 1, n, bc);
    device_strided_batch_vector<S> dres(1, 1, 1, bc);
    device_strided_batch_vector<rocblas_int> dsweeps(1, 1, 1, bc);
    device_strided_batch_vector<rocblas_int> dinfo(1, 1, 1, bc);
    CHECK_HIP_ERROR(dA.memcheck());
    CHECK_HIP_ERROR(dW.memcheck());
    CHECK_HIP_ERROR(dres.memcheck());
    CHECK_HIP_ERROR(dsweeps.memcheck());
    CHECK_HIP_ERROR(dinfo.memcheck());
    CHECK_HIP_ERROR(hipMemcpy(dA.data(), hA.data(), sizeof(T) * hA.size(), hipMemcpyHostToDevice));

    CHECK_ROCBLAS_ERROR(rocsolver_syevj_heevj(true, handle, rocblas_esort_ascending,
                                              rocblas_evect_original, uplo, n, dA.data(), n, stA,
                                              S(0), dres.data(), max_sweeps, dsweeps.data(),
                                              dW.data(), rocblas_stride(n), dinfo.data(), bc));

    r.W.resize(size_t(n) * bc);
    r.V.resize(size_t(stA) * bc);
    r.residual.resize(bc);
    r.n_sweeps.resize(bc);
    r.info.resize(bc);
    CHECK_HIP_ERROR(hipMemcpy(r.W.data(), dW.data(), sizeof(S) * r.W.size(), hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(hipMemcpy(r.V.data(), dA.data(), sizeof(T) * r.V.size(), hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(hipMemcpy(r.residual.data(), dres.data(), sizeof(S) * bc, hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(hipMemcpy(r.n_sweeps.data(), dsweeps.data(), sizeof(rocblas_int) * bc,
                              hipMemcpyDeviceToHost));
    CHECK_HIP_ERROR(
        hipMemcpy(r.info.data(), dinfo.data(), sizeof(rocblas_int) * bc, hipMemcpyDeviceToHost));
}

/* n-by-n Hilbert matrix: dense and far from diagonal, so one sweep cannot diagonalize it. */
vector<float> hilbert(rocblas_int n)
{
    vector<float> A(size_t(n) * n);
    for(rocblas_int i = 0; i < n; i++)
        for(rocblas_int j = 0; j < n; j++)
            A[i + j * n] = 1.0f / float(i + j + 1);
    return A;
}

} // namespace

/* A run stopped by max_sweeps reports info = 1 on both sides of the small-kernel
   switch (n <= 58 small, n = 59 blocked). */
TEST(checkin_lapack, SYEVJ_reports_non_convergence)
{
    for(rocblas_int n : {8, 58, 59})
    {
        syevj_result<float> full, capped;
        run_syevj(full, n, hilbert(n));
        ASSERT_EQ(full.info[0], 0) << "n = " << n;
        ASSERT_GT(full.n_sweeps[0], 1) << "n = " << n << ": converges too fast to exercise the cap";

        run_syevj(capped, n, hilbert(n), 1, 1);
        EXPECT_EQ(capped.info[0], 1) << "n = " << n << ": capped at one sweep";
        EXPECT_EQ(capped.n_sweeps[0], 1) << "n = " << n;
    }
}

/* A NaN entry reports non-convergence on both paths. */
TEST(checkin_lapack, SYEVJ_nan_reports_non_convergence)
{
    for(rocblas_int n : {8, 59})
    {
        auto hA = hilbert(n);
        hA[0 + 1 * n] = hA[1 + 0 * n] = std::numeric_limits<float>::quiet_NaN();
        syevj_result<float> r;
        run_syevj(r, n, hA);
        EXPECT_EQ(r.info[0], 1) << "n = " << n;
    }
}
