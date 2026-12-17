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

//
// Forced-clamp tests for the grid.x extents of the csrmv LRB kernels and of the
// adaptive partial_scale_y kernel (AISPARSE-662).
//
// Every LRB compute launch clamps grid.x with rocsparse::get_grid_size_x, i.e.
// to min(maxGridSize[0], (2^32 - 1) / blockDim.x) blocks. When the clamp binds,
// the host launches the GRID_STRIDE variant of the kernel, which grid-strides
// over the full logical block count; otherwise it launches the straight-line
// variant, one block per block index. The long-rows grid is further
// rounded down to a whole multiple of num_wgs_per_row, so that all workgroups
// cooperating on one row run in the same grid-stride wave (the spin-wait
// hand-off needs that). At real sizes the clamp needs more than 16.7M blocks.
// These tests shrink handle->properties.maxGridSize[0] to a few blocks for the
// compute stage instead, so a small matrix runs through the clamped, looping
// path, and compare y against a host reference.
//
// BINS. LRB puts row i in bin ceil(log2(nnz_i)) (0 for an empty row) and
// launches one kernel per non-empty bin:
//
//   bins 0-1    csrmvn_lrb_short_rows_kernel      ceil(rows / 256) blocks
//   bins 2-4    csrmvn_lrb_short_rows_2_kernel    ceil(rows / (1024 >> bin))
//   bins 5-8    csrmvn_lrb_medium_rows_warp_reduce_kernel, one wavefront per row
//   bins 9-10   csrmvn_lrb_medium_rows_kernel     one block per row
//   bins 11+    csrmvn_lrb_long_rows_kernel       num_wgs_per_row blocks per row
//
// The matrix below populates bins 0 to 14 with enough rows that every one of
// those grids is wider than 7 blocks, so each of the clamped limits 1, 2, 3 and
// 7 forces the stride loop. For long rows num_wgs_per_row is 3, 6, 11 and 22
// for bins 11 to 14, so the limits cover both "one row per wave" (grid raised
// to num_wgs_per_row) and "two rows per wave" (limit 7, bins 11 and 12).
// Results are checked per bin, so a failure names the kernel that dropped rows.
// LRB processes only bins 0 to 31, so its analysis rejects a row in bin 32 or
// above; the CsrmvLrbAnalysis tests check that limit (AISPARSE-1105).
//
// PARTIAL_SCALE_Y. The adaptive analysis trims leading and trailing runs of
// more than 32 * 256 empty rows out of the adaptive kernel; y is then scaled by
// beta over [0, first_row) and [last_row, m) in partial_scale_y_kernel, which
// only runs for beta != 1. The adaptive matrix has 20000 empty rows on each
// side, so that kernel needs about 40000 threads, i.e. well over 7 blocks.
//
// EXACT ARITHMETIC. Values are small integers, so every product and partial
// sum is exactly representable in float and double and the long-rows atomics
// cannot change the result. The comparison still uses a relative tolerance of a
// few ulps.
//
// TARGET: rocsparse-unit-test-device. The tests drive the public rocsparse_spmv
// entry point and need the complete handle type to reach handle->properties.
//
#include "unit_test_utils.hpp"

#include "rocsparse_csrmv_info.hpp"
#include "rocsparse_handle.hpp"
#include "rocsparse_mat_info.hpp"
#include "rocsparse_spmat_descr.hpp"

#include "rocsparse.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

using namespace rocsparse_ut;

namespace
{
    // Shrinks the grid.x limit that get_grid_size_x clamps against, and restores
    // it on scope exit so a failed assertion cannot leak into the next test.
    struct ScopedMaxGridSizeX
    {
        rocsparse_handle handle;
        int              saved;

        ScopedMaxGridSizeX(rocsparse_handle h, int limit)
            : handle(h)
            , saved(h->properties.maxGridSize[0])
        {
            handle->properties.maxGridSize[0] = limit;
        }

        ~ScopedMaxGridSizeX()
        {
            handle->properties.maxGridSize[0] = saved;
        }

        ScopedMaxGridSizeX(const ScopedMaxGridSizeX&) = delete;

        ScopedMaxGridSizeX& operator=(const ScopedMaxGridSizeX&) = delete;
    };

    constexpr int clamped_limits[] = {1, 2, 3, 7};

    constexpr int max_bin = 32;

    // Host CSR matrix. Converted to the index / value types under test on upload.
    struct HostCsr
    {
        int64_t              m   = 0;
        int64_t              n   = 0;
        int64_t              nnz = 0;
        std::vector<int64_t> row_ptr;
        std::vector<int64_t> col_ind;
        std::vector<double>  val;
    };

    int lrb_bin(int64_t row_len)
    {
        int bin = 0;
        while((int64_t(1) << bin) < row_len)
        {
            ++bin;
        }
        return bin;
    }

    const char* lrb_kernel_of_bin(int bin)
    {
        if(bin < 2)
        {
            return "csrmvn_lrb_short_rows_kernel";
        }
        if(bin < 5)
        {
            return "csrmvn_lrb_short_rows_2_kernel";
        }
        if(bin < 9)
        {
            return "csrmvn_lrb_medium_rows_warp_reduce_kernel";
        }
        if(bin < 11)
        {
            return "csrmvn_lrb_medium_rows_kernel";
        }
        return "csrmvn_lrb_long_rows_kernel";
    }

    // Builds a CSR matrix from a list of row lengths. Each row holds consecutive
    // column indices starting at a row-dependent offset, with values in [-2, 2].
    HostCsr make_matrix(const std::vector<int64_t>& row_len, int64_t n)
    {
        HostCsr a;
        a.m = static_cast<int64_t>(row_len.size());
        a.n = n;
        a.row_ptr.assign(a.m + 1, 0);
        for(int64_t i = 0; i < a.m; ++i)
        {
            a.row_ptr[i + 1] = a.row_ptr[i] + row_len[i];
        }
        a.nnz = a.row_ptr[a.m];
        a.col_ind.reserve(a.nnz);
        a.val.reserve(a.nnz);
        for(int64_t i = 0; i < a.m; ++i)
        {
            const int64_t base = (i * 131) % (n - row_len[i] + 1);
            for(int64_t k = 0; k < row_len[i]; ++k)
            {
                a.col_ind.push_back(base + k);
                a.val.push_back(static_cast<double>((i + k) % 5) - 2.0);
            }
        }
        return a;
    }

    // Rows spread over LRB bins 0 to 14 (and some empty rows), shuffled so that
    // the rows of a bin are not contiguous in the matrix.
    HostCsr make_lrb_matrix()
    {
        struct BinRows
        {
            int64_t min_len;
            int64_t max_len;
            int64_t rows;
        };

        const BinRows bins[] = {
            {0, 0, 64}, // bin 0, empty rows
            {1, 1, 3000}, // bin 0, 12 blocks
            {2, 2, 3000}, // bin 1, 12 blocks
            {3, 4, 4000}, // bin 2, 16 blocks
            {5, 8, 2000}, // bin 3, 16 blocks
            {9, 16, 2000}, // bin 4, 32 blocks
            {17, 32, 200}, // bin 5, 50 blocks of 4 wavefronts
            {33, 64, 200}, // bin 6
            {65, 128, 200}, // bin 7
            {129, 256, 200}, // bin 8
            {257, 512, 40}, // bin 9, 40 blocks
            {513, 1024, 40}, // bin 10
            {1025, 2048, 12}, // bin 11, 3 blocks per row, 36 blocks
            {2049, 4096, 8}, // bin 12, 6 blocks per row, 48 blocks
            {4097, 8192, 6}, // bin 13, 11 blocks per row, 66 blocks
            {8193, 16384, 4}, // bin 14, 22 blocks per row, 88 blocks
        };

        std::vector<int64_t> row_len;
        for(const BinRows& b : bins)
        {
            const int64_t span = b.max_len - b.min_len + 1;
            for(int64_t r = 0; r < b.rows; ++r)
            {
                // Hit both ends of the bin, including the exact power of two.
                row_len.push_back(r == 0 ? b.max_len : b.min_len + (r * 7) % span);
            }
        }

        std::mt19937 gen(662);
        std::shuffle(row_len.begin(), row_len.end(), gen);

        return make_matrix(row_len, 20000);
    }

    // 20000 empty rows, 3000 rows of 1 to 64 entries, then 20000 empty rows.
    HostCsr make_adaptive_matrix()
    {
        constexpr int64_t empty = 20000;
        constexpr int64_t body  = 3000;

        std::vector<int64_t> row_len(empty + body + empty, 0);
        for(int64_t i = 0; i < body; ++i)
        {
            row_len[empty + i] = 1 + (i * 13) % 64;
        }
        return make_matrix(row_len, 4096);
    }

    std::vector<double> make_x(int64_t n)
    {
        std::vector<double> x(n);
        for(int64_t i = 0; i < n; ++i)
        {
            x[i] = static_cast<double>(i % 7) - 3.0;
        }
        return x;
    }

    std::vector<double> make_y(int64_t m)
    {
        std::vector<double> y(m);
        for(int64_t i = 0; i < m; ++i)
        {
            y[i] = static_cast<double>(1 + i % 3);
        }
        return y;
    }

    std::vector<double> host_csrmv(const HostCsr&             a,
                                   double                     alpha,
                                   const std::vector<double>& x,
                                   double                     beta,
                                   std::vector<double>        y)
    {
        for(int64_t i = 0; i < a.m; ++i)
        {
            double sum = 0.0;
            for(int64_t p = a.row_ptr[i]; p < a.row_ptr[i + 1]; ++p)
            {
                sum += a.val[p] * x[a.col_ind[p]];
            }
            y[i] = alpha * sum + beta * y[i];
        }
        return y;
    }

    template <typename U>
    std::vector<U> convert(const std::vector<int64_t>& v)
    {
        return std::vector<U>(v.begin(), v.end());
    }

    template <typename T>
    std::vector<T> convert_values(const std::vector<double>& v)
    {
        std::vector<T> out(v.size());
        std::transform(v.begin(), v.end(), out.begin(), [](double d) { return static_cast<T>(d); });
        return out;
    }

    struct SpmvDescrs
    {
        rocsparse_spmat_descr mat = nullptr;
        rocsparse_dnvec_descr x   = nullptr;
        rocsparse_dnvec_descr y   = nullptr;

        SpmvDescrs() = default;

        SpmvDescrs(const SpmvDescrs&) = delete;

        SpmvDescrs& operator=(const SpmvDescrs&) = delete;

        ~SpmvDescrs()
        {
            if(mat != nullptr)
            {
                rocsparse_clients_log_rocsparse_error("rocsparse_destroy_spmat_descr",
                                                      rocsparse_destroy_spmat_descr(mat));
            }
            if(x != nullptr)
            {
                rocsparse_clients_log_rocsparse_error("rocsparse_destroy_dnvec_descr",
                                                      rocsparse_destroy_dnvec_descr(x));
            }
            if(y != nullptr)
            {
                rocsparse_clients_log_rocsparse_error("rocsparse_destroy_dnvec_descr",
                                                      rocsparse_destroy_dnvec_descr(y));
            }
        }
    };

    // y = alpha * A * x + beta * y through rocsparse_spmv (buffer size,
    // preprocess, compute). A non-zero clamp_limit shrinks maxGridSize[0] for
    // the compute stage, which is where the launches under test live.
    //
    // Returns an empty vector and records a gtest failure on any API error.
    template <typename T, typename I, typename J>
    std::vector<double> device_csrmv(rocsparse_handle           handle,
                                     const HostCsr&             a,
                                     rocsparse_spmv_alg         alg,
                                     double                     alpha_d,
                                     const std::vector<double>& x,
                                     double                     beta_d,
                                     const std::vector<double>& y_in,
                                     int                        clamp_limit)
    {
        device_vector<I> d_row_ptr(convert<I>(a.row_ptr));
        device_vector<J> d_col_ind(convert<J>(a.col_ind));
        device_vector<T> d_val(convert_values<T>(a.val));
        device_vector<T> d_x(convert_values<T>(x));
        device_vector<T> d_y(convert_values<T>(y_in));

        if(d_row_ptr.ptr == nullptr || d_col_ind.ptr == nullptr || d_val.ptr == nullptr
           || d_x.ptr == nullptr || d_y.ptr == nullptr)
        {
            ADD_FAILURE() << "device allocation failed";
            return {};
        }

        SpmvDescrs descrs;
        if(rocsparse_create_csr_descr(&descrs.mat,
                                      a.m,
                                      a.n,
                                      a.nnz,
                                      d_row_ptr.ptr,
                                      d_col_ind.ptr,
                                      d_val.ptr,
                                      it_of<I>(),
                                      it_of<J>(),
                                      rocsparse_index_base_zero,
                                      dt_of<T>())
               != rocsparse_status_success
           || rocsparse_create_dnvec_descr(&descrs.x, a.n, d_x.ptr, dt_of<T>())
                  != rocsparse_status_success
           || rocsparse_create_dnvec_descr(&descrs.y, a.m, d_y.ptr, dt_of<T>())
                  != rocsparse_status_success)
        {
            ADD_FAILURE() << "descriptor creation failed";
            return {};
        }

        const T alpha = static_cast<T>(alpha_d);
        const T beta  = static_cast<T>(beta_d);

        auto spmv = [&](rocsparse_spmv_stage stage, size_t* buffer_size, void* buffer) {
            return rocsparse_spmv(handle,
                                  rocsparse_operation_none,
                                  &alpha,
                                  descrs.mat,
                                  descrs.x,
                                  &beta,
                                  descrs.y,
                                  dt_of<T>(),
                                  alg,
                                  stage,
                                  buffer_size,
                                  buffer);
        };

        size_t           buffer_size = 0;
        rocsparse_status status = spmv(rocsparse_spmv_stage_buffer_size, &buffer_size, nullptr);
        if(status != rocsparse_status_success)
        {
            ADD_FAILURE() << "rocsparse_spmv buffer_size returned status " << status;
            return {};
        }

        device_vector<char> d_buffer(buffer_size > 0 ? buffer_size : size_t(1));
        if(d_buffer.ptr == nullptr)
        {
            ADD_FAILURE() << "temp buffer allocation of " << buffer_size << " bytes failed";
            return {};
        }

        status = spmv(rocsparse_spmv_stage_preprocess, &buffer_size, d_buffer.ptr);
        if(status != rocsparse_status_success)
        {
            ADD_FAILURE() << "rocsparse_spmv preprocess returned status " << status;
            return {};
        }

        {
            std::unique_ptr<ScopedMaxGridSizeX> clamp;
            if(clamp_limit > 0)
            {
                clamp.reset(new ScopedMaxGridSizeX(handle, clamp_limit));
            }
            status = spmv(rocsparse_spmv_stage_compute, &buffer_size, d_buffer.ptr);
        }
        if(status != rocsparse_status_success)
        {
            ADD_FAILURE() << "rocsparse_spmv compute returned status " << status;
            return {};
        }

        if(hipDeviceSynchronize() != hipSuccess)
        {
            ADD_FAILURE() << "hipDeviceSynchronize failed";
            return {};
        }

        const std::vector<T> y = to_host(d_y);
        return std::vector<double>(y.begin(), y.end());
    }

    template <typename T>
    bool near(double got, double want)
    {
        const double tol = 4.0 * std::numeric_limits<T>::epsilon() * std::max(1.0, std::abs(want));
        return std::abs(got - want) <= tol;
    }

    // Compares y per LRB bin, so a failure names the kernel that owns the rows.
    template <typename T>
    void expect_lrb_match(const HostCsr&             a,
                          const std::vector<double>& got,
                          const std::vector<double>& want,
                          const std::string&         what)
    {
        ASSERT_EQ(got.size(), want.size());

        std::vector<int64_t> rows(max_bin, 0);
        std::vector<int64_t> bad(max_bin, 0);
        std::vector<int64_t> first_bad(max_bin, -1);
        for(int64_t i = 0; i < a.m; ++i)
        {
            const int bin = lrb_bin(a.row_ptr[i + 1] - a.row_ptr[i]);
            ++rows[bin];
            if(!near<T>(got[i], want[i]))
            {
                if(bad[bin]++ == 0)
                {
                    first_bad[bin] = i;
                }
            }
        }

        for(int bin = 0; bin < max_bin; ++bin)
        {
            if(rows[bin] == 0)
            {
                continue;
            }
            const int64_t i = first_bad[bin];
            EXPECT_EQ(bad[bin], 0)
                << what << ": " << lrb_kernel_of_bin(bin) << " (bin " << bin << ") got " << bad[bin]
                << " of " << rows[bin] << " rows wrong; first is row " << i << " with "
                << (i >= 0 ? a.row_ptr[i + 1] - a.row_ptr[i] : 0) << " entries, got "
                << (i >= 0 ? got[i] : 0.0) << " want " << (i >= 0 ? want[i] : 0.0);
        }
    }

    template <typename T>
    void expect_adaptive_match(const std::vector<double>& got,
                               const std::vector<double>& want,
                               const std::string&         what)
    {
        ASSERT_EQ(got.size(), want.size());

        int64_t bad   = 0;
        int64_t first = -1;
        for(size_t i = 0; i < got.size(); ++i)
        {
            if(!near<T>(got[i], want[i]))
            {
                if(bad++ == 0)
                {
                    first = static_cast<int64_t>(i);
                }
            }
        }
        EXPECT_EQ(bad, 0) << what << ": " << bad << " of " << got.size()
                          << " rows wrong; first is row " << first << ", got "
                          << (first >= 0 ? got[first] : 0.0) << " want "
                          << (first >= 0 ? want[first] : 0.0);
    }

    std::string describe(const char* alg, int clamp_limit, double beta)
    {
        std::ostringstream os;
        os << alg << ", maxGridSize[0] = ";
        if(clamp_limit > 0)
        {
            os << clamp_limit;
        }
        else
        {
            os << "unclamped";
        }
        os << ", beta = " << beta;
        return os.str();
    }

    constexpr double lrb_alpha = 2.0;
    constexpr double lrb_beta  = -3.0;

    template <typename T, typename I, typename J>
    void check_lrb(rocsparse_handle handle, bool clamped)
    {
        const HostCsr             a    = make_lrb_matrix();
        const std::vector<double> x    = make_x(a.n);
        const std::vector<double> y    = make_y(a.m);
        const std::vector<double> want = host_csrmv(a, lrb_alpha, x, lrb_beta, y);

        const std::vector<int> limits
            = clamped ? std::vector<int>(std::begin(clamped_limits), std::end(clamped_limits))
                      : std::vector<int>{0};
        for(const int limit : limits)
        {
            const std::vector<double> got = device_csrmv<T, I, J>(
                handle, a, rocsparse_spmv_alg_csr_lrb, lrb_alpha, x, lrb_beta, y, limit);
            expect_lrb_match<T>(a, got, want, describe("lrb", limit, lrb_beta));
        }
    }

    template <typename T, typename I, typename J>
    void check_adaptive_partial_scale_y(rocsparse_handle handle, bool clamped)
    {
        const HostCsr             a     = make_adaptive_matrix();
        const std::vector<double> x     = make_x(a.n);
        const std::vector<double> y     = make_y(a.m);
        const double              alpha = 2.0;

        const std::vector<int> limits
            = clamped ? std::vector<int>(std::begin(clamped_limits), std::end(clamped_limits))
                      : std::vector<int>{0};

        // beta = 0 takes the store-zero branch of partial_scale_y, beta = -3 the
        // multiply branch. beta = 1 skips the kernel entirely.
        for(const double beta : {-3.0, 0.0})
        {
            const std::vector<double> want = host_csrmv(a, alpha, x, beta, y);
            for(const int limit : limits)
            {
                const std::vector<double> got = device_csrmv<T, I, J>(
                    handle, a, rocsparse_spmv_alg_csr_adaptive, alpha, x, beta, y, limit);
                expect_adaptive_match<T>(got, want, describe("adaptive", limit, beta));
            }
        }
    }

    enum class SpmvApi
    {
        v1,
        v2
    };

    // Bytes in use in the default stream-ordered memory pool of the current device
    // once the device is idle, or std::nullopt if the device has no such pool.
    std::optional<uint64_t> pool_used_bytes()
    {
        int device          = 0;
        int pools_supported = 0;
        if(hipGetDevice(&device) != hipSuccess
           || hipDeviceGetAttribute(
                  &pools_supported, hipDeviceAttributeMemoryPoolsSupported, device)
                  != hipSuccess
           || !pools_supported)
        {
            return std::nullopt;
        }
        hipMemPool_t pool = nullptr;
        uint64_t     used = 0;
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
        EXPECT_EQ(hipDeviceGetMemPool(&pool, device), hipSuccess);
        EXPECT_EQ(hipMemPoolGetAttribute(pool, hipMemPoolAttrUsedMemCurrent, &used), hipSuccess);
        return used;
    }

    // SpMV preprocess with LRB on a matrix whose row i (CSR, lens.size() x max
    // len) or column i (CSC, max len x lens.size()) has lens[i] non-zeros. The
    // analysis reads only the row or column pointers, so one-element index,
    // value and vector arrays are enough. A rejected analysis must attach no
    // info to the descriptor and return its device memory to the pool. After a
    // successful rocsparse_spmv preprocess, inspect gets the matrix descriptor.
    void check_lrb_preprocess(rocsparse_handle                                  handle,
                              rocsparse_format                                  format,
                              rocsparse_operation                               trans,
                              const std::vector<int64_t>&                       lens,
                              rocsparse_status                                  expected,
                              SpmvApi                                           api = SpmvApi::v1,
                              const std::function<void(rocsparse_spmat_descr)>& inspect = {})
    {
        std::vector<int64_t> h_ptr{0};
        for(const int64_t len : lens)
        {
            h_ptr.push_back(h_ptr.back() + len);
        }
        const int64_t lines   = static_cast<int64_t>(lens.size());
        const int64_t max_len = *std::max_element(lens.begin(), lens.end());
        const int64_t nnz     = h_ptr.back();

        device_vector<int64_t> d_ptr(h_ptr);
        device_vector<int64_t> d_ind(std::vector<int64_t>{0});
        device_vector<float>   d_val(std::vector<float>{1.0f});
        device_vector<float>   d_x(std::vector<float>{1.0f});
        device_vector<float>   d_y(std::vector<float>{1.0f});
        ASSERT_NE(d_ptr.ptr, nullptr);
        ASSERT_NE(d_ind.ptr, nullptr);
        ASSERT_NE(d_val.ptr, nullptr);
        ASSERT_NE(d_x.ptr, nullptr);
        ASSERT_NE(d_y.ptr, nullptr);

        const bool    csr  = (format == rocsparse_format_csr);
        const int64_t rows = csr ? lines : max_len;
        const int64_t cols = csr ? max_len : lines;

        const auto create = csr ? rocsparse_create_csr_descr : rocsparse_create_csc_descr;
        SpmvDescrs descrs;
        ASSERT_EQ(create(&descrs.mat,
                         rows,
                         cols,
                         nnz,
                         d_ptr.ptr,
                         d_ind.ptr,
                         d_val.ptr,
                         rocsparse_indextype_i64,
                         rocsparse_indextype_i64,
                         rocsparse_index_base_zero,
                         rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        const bool none = (trans == rocsparse_operation_none);
        ASSERT_EQ(rocsparse_create_dnvec_descr(
                      &descrs.x, none ? cols : rows, d_x.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        ASSERT_EQ(rocsparse_create_dnvec_descr(
                      &descrs.y, none ? rows : cols, d_y.ptr, rocsparse_datatype_f32_r),
                  rocsparse_status_success);

        const float alpha = 1.0f;
        const float beta  = 0.0f;

        if(api == SpmvApi::v2)
        {
            rocsparse_spmv_descr     spmv     = nullptr;
            const rocsparse_spmv_alg alg      = rocsparse_spmv_alg_csr_lrb;
            const rocsparse_datatype datatype = rocsparse_datatype_f32_r;
            ASSERT_EQ(rocsparse_create_spmv_descr(&spmv), rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv_set_input(
                          handle, spmv, rocsparse_spmv_input_alg, &alg, sizeof(alg), nullptr),
                      rocsparse_status_success);
            EXPECT_EQ(
                rocsparse_spmv_set_input(
                    handle, spmv, rocsparse_spmv_input_operation, &trans, sizeof(trans), nullptr),
                rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv_set_input(handle,
                                               spmv,
                                               rocsparse_spmv_input_scalar_datatype,
                                               &datatype,
                                               sizeof(datatype),
                                               nullptr),
                      rocsparse_status_success);
            EXPECT_EQ(rocsparse_spmv_set_input(handle,
                                               spmv,
                                               rocsparse_spmv_input_compute_datatype,
                                               &datatype,
                                               sizeof(datatype),
                                               nullptr),
                      rocsparse_status_success);

            auto v2_spmv = [&](rocsparse_v2_spmv_stage stage, const float* a, const float* b) {
                size_t buffer_size = 0;
                EXPECT_EQ(
                    rocsparse_v2_spmv_buffer_size(
                        handle, spmv, descrs.mat, descrs.x, descrs.y, stage, &buffer_size, nullptr),
                    rocsparse_status_success);
                device_vector<char> buffer(buffer_size > 0 ? buffer_size : size_t(1));
                return rocsparse_v2_spmv(handle,
                                         spmv,
                                         a,
                                         descrs.mat,
                                         descrs.x,
                                         b,
                                         descrs.y,
                                         stage,
                                         buffer_size,
                                         buffer_size > 0 ? buffer.ptr : nullptr,
                                         nullptr);
            };

            const std::optional<uint64_t> pool_before = pool_used_bytes();
            const rocsparse_status        analysis_status
                = v2_spmv(rocsparse_v2_spmv_stage_analysis, &alpha, &beta);
            EXPECT_EQ(analysis_status, expected);
            if(analysis_status == rocsparse_status_not_implemented)
            {
                EXPECT_EQ(pool_used_bytes(), pool_before);

                // rocsparse_v2_spmv records the stage only after a successful analysis.
                // alpha = 0 and beta = 1 leave y alone if the compute stage runs anyway.
                const float zero = 0.0f;
                const float one  = 1.0f;
                EXPECT_EQ(v2_spmv(rocsparse_v2_spmv_stage_compute, &zero, &one),
                          rocsparse_status_invalid_value);
            }
            EXPECT_EQ(rocsparse_destroy_spmv_descr(spmv), rocsparse_status_success);
            return;
        }

        auto spmv = [&](rocsparse_spmv_stage stage, size_t* size, void* buffer) {
            return rocsparse_spmv(handle,
                                  trans,
                                  &alpha,
                                  descrs.mat,
                                  descrs.x,
                                  &beta,
                                  descrs.y,
                                  rocsparse_datatype_f32_r,
                                  rocsparse_spmv_alg_csr_lrb,
                                  stage,
                                  size,
                                  buffer);
        };

        size_t size = 0;
        ASSERT_EQ(spmv(rocsparse_spmv_stage_buffer_size, &size, nullptr), rocsparse_status_success);
        device_vector<char> d_buffer(size > 0 ? size : size_t(1));
        ASSERT_NE(d_buffer.ptr, nullptr);

        const std::optional<uint64_t> pool_before = pool_used_bytes();
        ASSERT_EQ(spmv(rocsparse_spmv_stage_preprocess, &size, d_buffer.ptr), expected);
        if(expected == rocsparse_status_success)
        {
            if(inspect)
            {
                inspect(descrs.mat);
            }
        }
        else
        {
            EXPECT_EQ(descrs.mat->info->get_csrmv_info(), nullptr);
            EXPECT_EQ(pool_used_bytes(), pool_before);
        }
    }

    using CsrmvLrbGrids      = HandleTest;
    using CsrmvAdaptiveGrids = HandleTest;
    using CsrmvLrbAnalysis   = HandleTest;
}

// ---------------------------------------------------------------------------
// LRB, grid.x clamped to 1, 2, 3 and 7 blocks for every kernel.
// ---------------------------------------------------------------------------

TEST_F(CsrmvLrbGrids, clamped_grid_stride_f32_i32)
{
    check_lrb<float, int32_t, int32_t>(handle, true);
}

TEST_F(CsrmvLrbGrids, clamped_grid_stride_f64_i32)
{
    check_lrb<double, int32_t, int32_t>(handle, true);
}

TEST_F(CsrmvLrbGrids, clamped_grid_stride_f32_i64)
{
    check_lrb<float, int64_t, int64_t>(handle, true);
}

TEST_F(CsrmvLrbGrids, clamped_grid_stride_f64_i64)
{
    check_lrb<double, int64_t, int64_t>(handle, true);
}

TEST_F(CsrmvLrbGrids, clamped_grid_stride_f32_i64_i32)
{
    check_lrb<float, int64_t, int32_t>(handle, true);
}

TEST_F(CsrmvLrbGrids, clamped_grid_stride_f64_i64_i32)
{
    check_lrb<double, int64_t, int32_t>(handle, true);
}

// Control: the same problems with the real grid.x limit, which run the
// straight-line variants. If this fails the clamped cases above prove nothing.
TEST_F(CsrmvLrbGrids, unclamped_grid_matches_host)
{
    check_lrb<float, int32_t, int32_t>(handle, false);
    check_lrb<double, int32_t, int32_t>(handle, false);
    check_lrb<float, int64_t, int64_t>(handle, false);
    check_lrb<double, int64_t, int64_t>(handle, false);
    check_lrb<float, int64_t, int32_t>(handle, false);
    check_lrb<double, int64_t, int32_t>(handle, false);
}

// ---------------------------------------------------------------------------
// LRB processes bins 0 to 31, i.e. rows of up to 2^31 non-zeros. A longer row
// falls in bin 32 or above, which LRB does not process, so the analysis must
// reject it. Such a row needs 64-bit offsets and 64-bit column indices.
// The LRB kernels run only for a CSR operation_none, which is also what a CSC
// transpose is analysed as. rocsparse_spmv computes every other operation with
// row split, so those must not be rejected.
// ---------------------------------------------------------------------------

TEST_F(CsrmvLrbAnalysis, rejects_row_longer_than_2_pow_31)
{
    check_lrb_preprocess(handle,
                         rocsparse_format_csr,
                         rocsparse_operation_none,
                         {(int64_t(1) << 31) + 1},
                         rocsparse_status_not_implemented);
}

// INT64_MAX non-zeros is bin 63, the last of the lrb_num_bin_counters counters.
TEST_F(CsrmvLrbAnalysis, rejects_row_in_bin_63)
{
    check_lrb_preprocess(handle,
                         rocsparse_format_csr,
                         rocsparse_operation_none,
                         {std::numeric_limits<int64_t>::max()},
                         rocsparse_status_not_implemented);
}

TEST_F(CsrmvLrbAnalysis, v2_rejects_row_longer_than_2_pow_31)
{
    check_lrb_preprocess(handle,
                         rocsparse_format_csr,
                         rocsparse_operation_none,
                         {(int64_t(1) << 31) + 1},
                         rocsparse_status_not_implemented,
                         SpmvApi::v2);
}

// A row of exactly 2^31 non-zeros is in bin 31, the last bin LRB processes.
// Between two rows of bin 0, phase 2 starts bin 31 at index 2 of rows_bins and
// phase 3 stores row 1 there.
TEST_F(CsrmvLrbAnalysis, accepts_row_of_2_pow_31)
{
    check_lrb_preprocess(handle,
                         rocsparse_format_csr,
                         rocsparse_operation_none,
                         {1, int64_t(1) << 31, 1},
                         rocsparse_status_success,
                         SpmvApi::v1,
                         [](rocsparse_spmat_descr mat) {
                             const rocsparse_csrmv_info info = mat->info->get_csrmv_info();
                             ASSERT_NE(info, nullptr);
                             ASSERT_NE(info->lrb.n_rows_bins, nullptr);
                             ASSERT_NE(info->lrb.rows_bins, nullptr);
                             EXPECT_EQ(info->lrb.nRowsBins[0], 2);
                             EXPECT_EQ(info->lrb.nRowsBins[31], 1);

                             std::vector<int64_t> n_rows_bins(rocsparse::lrb_num_bins);
                             std::vector<int64_t> rows_bins(3);
                             ASSERT_EQ(hipMemcpy(n_rows_bins.data(),
                                                 info->lrb.n_rows_bins,
                                                 sizeof(int64_t) * n_rows_bins.size(),
                                                 hipMemcpyDeviceToHost),
                                       hipSuccess);
                             ASSERT_EQ(hipMemcpy(rows_bins.data(),
                                                 info->lrb.rows_bins,
                                                 sizeof(int64_t) * rows_bins.size(),
                                                 hipMemcpyDeviceToHost),
                                       hipSuccess);
                             EXPECT_EQ(n_rows_bins[31], 2);
                             EXPECT_EQ(rows_bins[2], 1);
                             std::sort(rows_bins.begin(), rows_bins.begin() + 2);
                             EXPECT_EQ(rows_bins[0], 0);
                             EXPECT_EQ(rows_bins[1], 2);
                         });
}

TEST_F(CsrmvLrbAnalysis, csc_transpose_rejects_column_longer_than_2_pow_31)
{
    for(const rocsparse_operation trans :
        {rocsparse_operation_transpose, rocsparse_operation_conjugate_transpose})
    {
        SCOPED_TRACE(trans);
        check_lrb_preprocess(handle,
                             rocsparse_format_csc,
                             trans,
                             {(int64_t(1) << 31) + 1},
                             rocsparse_status_not_implemented);
    }
}

TEST_F(CsrmvLrbAnalysis, v2_csc_transpose_rejects_column_longer_than_2_pow_31)
{
    check_lrb_preprocess(handle,
                         rocsparse_format_csc,
                         rocsparse_operation_transpose,
                         {(int64_t(1) << 31) + 1},
                         rocsparse_status_not_implemented,
                         SpmvApi::v2);
}

TEST_F(CsrmvLrbAnalysis, csr_transpose_accepts_row_longer_than_2_pow_31)
{
    for(const rocsparse_operation trans :
        {rocsparse_operation_transpose, rocsparse_operation_conjugate_transpose})
    {
        SCOPED_TRACE(trans);
        check_lrb_preprocess(handle,
                             rocsparse_format_csr,
                             trans,
                             {(int64_t(1) << 31) + 1},
                             rocsparse_status_success);
    }
}

TEST_F(CsrmvLrbAnalysis, csc_none_accepts_column_longer_than_2_pow_31)
{
    check_lrb_preprocess(handle,
                         rocsparse_format_csc,
                         rocsparse_operation_none,
                         {(int64_t(1) << 31) + 1},
                         rocsparse_status_success);
}

namespace
{
    // Helper that creates a 3x3 CSR or CSC matrix with A * x = {7, 6, 19}
    // (for CSR with op_none, or CSC with op_transpose) and runs a sequence of
    // spmv preprocess / compute calls on the same descriptor.
    struct SmallSpmvFixture
    {
        rocsparse_spmat_descr mat{};
        rocsparse_dnvec_descr vec_x{};
        rocsparse_dnvec_descr vec_y{};
        int32_t*              d_ptr{};
        int32_t*              d_ind{};
        double*               d_val{};
        double*               d_x{};
        double*               d_y{};
        void*                 d_buf{};
        size_t                buf_size{};

        void init(rocsparse_format format)
        {
            const std::vector<int32_t> h_ptr = {0, 2, 3, 5};
            const std::vector<int32_t> h_ind = {0, 2, 1, 0, 2};
            const std::vector<double>  h_val = {1.0, 2.0, 3.0, 4.0, 5.0};
            const std::vector<double>  h_x   = {1.0, 2.0, 3.0};
            const std::vector<double>  h_y   = {-1.0, -1.0, -1.0};

            ASSERT_EQ(hipMalloc(&d_ptr, h_ptr.size() * sizeof(int32_t)), hipSuccess);
            ASSERT_EQ(hipMalloc(&d_ind, h_ind.size() * sizeof(int32_t)), hipSuccess);
            ASSERT_EQ(hipMalloc(&d_val, h_val.size() * sizeof(double)), hipSuccess);
            ASSERT_EQ(hipMalloc(&d_x, h_x.size() * sizeof(double)), hipSuccess);
            ASSERT_EQ(hipMalloc(&d_y, h_y.size() * sizeof(double)), hipSuccess);

            ASSERT_EQ(
                hipMemcpy(
                    d_ptr, h_ptr.data(), h_ptr.size() * sizeof(int32_t), hipMemcpyHostToDevice),
                hipSuccess);
            ASSERT_EQ(
                hipMemcpy(
                    d_ind, h_ind.data(), h_ind.size() * sizeof(int32_t), hipMemcpyHostToDevice),
                hipSuccess);
            ASSERT_EQ(
                hipMemcpy(
                    d_val, h_val.data(), h_val.size() * sizeof(double), hipMemcpyHostToDevice),
                hipSuccess);
            ASSERT_EQ(
                hipMemcpy(d_x, h_x.data(), h_x.size() * sizeof(double), hipMemcpyHostToDevice),
                hipSuccess);
            ASSERT_EQ(
                hipMemcpy(d_y, h_y.data(), h_y.size() * sizeof(double), hipMemcpyHostToDevice),
                hipSuccess);

            if(format == rocsparse_format_csr)
            {
                ASSERT_EQ(rocsparse_create_csr_descr(&mat,
                                                     3,
                                                     3,
                                                     5,
                                                     d_ptr,
                                                     d_ind,
                                                     d_val,
                                                     rocsparse_indextype_i32,
                                                     rocsparse_indextype_i32,
                                                     rocsparse_index_base_zero,
                                                     rocsparse_datatype_f64_r),
                          rocsparse_status_success);
            }
            else
            {
                ASSERT_EQ(rocsparse_create_csc_descr(&mat,
                                                     3,
                                                     3,
                                                     5,
                                                     d_ptr,
                                                     d_ind,
                                                     d_val,
                                                     rocsparse_indextype_i32,
                                                     rocsparse_indextype_i32,
                                                     rocsparse_index_base_zero,
                                                     rocsparse_datatype_f64_r),
                          rocsparse_status_success);
            }

            ASSERT_EQ(rocsparse_create_dnvec_descr(&vec_x, 3, d_x, rocsparse_datatype_f64_r),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_create_dnvec_descr(&vec_y, 3, d_y, rocsparse_datatype_f64_r),
                      rocsparse_status_success);
        }

        rocsparse_status run_stage(rocsparse_handle     handle,
                                   rocsparse_operation  trans,
                                   rocsparse_spmv_alg   alg,
                                   rocsparse_spmv_stage stage)
        {
            const double alpha = 1.0;
            const double beta  = 0.0;
            return rocsparse_spmv(handle,
                                  trans,
                                  &alpha,
                                  mat,
                                  vec_x,
                                  &beta,
                                  vec_y,
                                  rocsparse_datatype_f64_r,
                                  alg,
                                  stage,
                                  &buf_size,
                                  d_buf);
        }

        void reset_y()
        {
            const std::vector<double> h_y = {-1.0, -1.0, -1.0};
            ASSERT_EQ(
                hipMemcpy(d_y, h_y.data(), h_y.size() * sizeof(double), hipMemcpyHostToDevice),
                hipSuccess);
        }

        void check_y()
        {
            std::vector<double> h_y(3, 0.0);
            ASSERT_EQ(
                hipMemcpy(h_y.data(), d_y, h_y.size() * sizeof(double), hipMemcpyDeviceToHost),
                hipSuccess);
            EXPECT_DOUBLE_EQ(h_y[0], 7.0);
            EXPECT_DOUBLE_EQ(h_y[1], 6.0);
            EXPECT_DOUBLE_EQ(h_y[2], 19.0);
        }

        ~SmallSpmvFixture()
        {
            if(vec_y != nullptr)
                EXPECT_EQ(rocsparse_destroy_dnvec_descr(vec_y), rocsparse_status_success);
            if(vec_x != nullptr)
                EXPECT_EQ(rocsparse_destroy_dnvec_descr(vec_x), rocsparse_status_success);
            if(mat != nullptr)
                EXPECT_EQ(rocsparse_destroy_spmat_descr(mat), rocsparse_status_success);
            if(d_buf != nullptr)
                EXPECT_EQ(hipFree(d_buf), hipSuccess);
            if(d_y != nullptr)
                EXPECT_EQ(hipFree(d_y), hipSuccess);
            if(d_x != nullptr)
                EXPECT_EQ(hipFree(d_x), hipSuccess);
            if(d_val != nullptr)
                EXPECT_EQ(hipFree(d_val), hipSuccess);
            if(d_ind != nullptr)
                EXPECT_EQ(hipFree(d_ind), hipSuccess);
            if(d_ptr != nullptr)
                EXPECT_EQ(hipFree(d_ptr), hipSuccess);
        }
    };
}

TEST_F(CsrmvLrbAnalysis, switch_alg_reanalyse_and_apply)
{
    const std::pair<rocsparse_spmv_alg, rocsparse_spmv_alg> pairs[] = {
        {rocsparse_spmv_alg_csr_adaptive, rocsparse_spmv_alg_csr_lrb},
        {rocsparse_spmv_alg_csr_lrb, rocsparse_spmv_alg_csr_nnzsplit},
        {rocsparse_spmv_alg_csr_nnzsplit, rocsparse_spmv_alg_csr_adaptive},
    };

    for(const auto& [alg_a, alg_b] : pairs)
    {
        SCOPED_TRACE(alg_a);
        SCOPED_TRACE(alg_b);
        SmallSpmvFixture f;
        f.init(rocsparse_format_csr);
        ASSERT_FALSE(HasFatalFailure());

        // Analysis A, apply A
        ASSERT_EQ(
            f.run_stage(handle, rocsparse_operation_none, alg_a, rocsparse_spmv_stage_preprocess),
            rocsparse_status_success);
        ASSERT_EQ(
            f.run_stage(handle, rocsparse_operation_none, alg_a, rocsparse_spmv_stage_compute),
            rocsparse_status_success);
        f.check_y();

        // Analysis B, apply B on the same descriptor
        f.reset_y();
        ASSERT_EQ(
            f.run_stage(handle, rocsparse_operation_none, alg_b, rocsparse_spmv_stage_preprocess),
            rocsparse_status_success);
        ASSERT_EQ(
            f.run_stage(handle, rocsparse_operation_none, alg_b, rocsparse_spmv_stage_compute),
            rocsparse_status_success);
        f.check_y();
    }

    // CSC (shares csrmv_info slot) with transpose
    {
        SmallSpmvFixture f;
        f.init(rocsparse_format_csc);
        ASSERT_FALSE(HasFatalFailure());

        ASSERT_EQ(f.run_stage(handle,
                              rocsparse_operation_transpose,
                              rocsparse_spmv_alg_csr_adaptive,
                              rocsparse_spmv_stage_preprocess),
                  rocsparse_status_success);
        ASSERT_EQ(f.run_stage(handle,
                              rocsparse_operation_transpose,
                              rocsparse_spmv_alg_csr_adaptive,
                              rocsparse_spmv_stage_compute),
                  rocsparse_status_success);
        f.check_y();

        f.reset_y();
        ASSERT_EQ(f.run_stage(handle,
                              rocsparse_operation_transpose,
                              rocsparse_spmv_alg_csr_lrb,
                              rocsparse_spmv_stage_preprocess),
                  rocsparse_status_success);
        ASSERT_EQ(f.run_stage(handle,
                              rocsparse_operation_transpose,
                              rocsparse_spmv_alg_csr_lrb,
                              rocsparse_spmv_stage_compute),
                  rocsparse_status_success);
        f.check_y();
    }
}

TEST_F(CsrmvLrbAnalysis, switch_alg_without_reanalysis_fails)
{
    const std::pair<rocsparse_spmv_alg, rocsparse_spmv_alg> pairs[] = {
        {rocsparse_spmv_alg_csr_adaptive, rocsparse_spmv_alg_csr_lrb},
        {rocsparse_spmv_alg_csr_lrb, rocsparse_spmv_alg_csr_adaptive},
        {rocsparse_spmv_alg_csr_nnzsplit, rocsparse_spmv_alg_csr_lrb},
        {rocsparse_spmv_alg_csr_lrb, rocsparse_spmv_alg_csr_nnzsplit},
        {rocsparse_spmv_alg_csr_adaptive, rocsparse_spmv_alg_csr_nnzsplit},
        {rocsparse_spmv_alg_csr_nnzsplit, rocsparse_spmv_alg_csr_adaptive},
    };

    for(const auto& [alg_a, alg_b] : pairs)
    {
        SCOPED_TRACE(alg_a);
        SCOPED_TRACE(alg_b);
        SmallSpmvFixture f;
        f.init(rocsparse_format_csr);
        ASSERT_FALSE(HasFatalFailure());

        // Analysis A, analysis B, apply A -> error
        ASSERT_EQ(
            f.run_stage(handle, rocsparse_operation_none, alg_a, rocsparse_spmv_stage_preprocess),
            rocsparse_status_success);
        ASSERT_EQ(
            f.run_stage(handle, rocsparse_operation_none, alg_b, rocsparse_spmv_stage_preprocess),
            rocsparse_status_success);
        EXPECT_EQ(
            f.run_stage(handle, rocsparse_operation_none, alg_a, rocsparse_spmv_stage_compute),
            rocsparse_status_invalid_value);
    }

    // CSC (shares csrmv_info slot) with transpose
    {
        SmallSpmvFixture f;
        f.init(rocsparse_format_csc);
        ASSERT_FALSE(HasFatalFailure());

        ASSERT_EQ(f.run_stage(handle,
                              rocsparse_operation_transpose,
                              rocsparse_spmv_alg_csr_adaptive,
                              rocsparse_spmv_stage_preprocess),
                  rocsparse_status_success);
        ASSERT_EQ(f.run_stage(handle,
                              rocsparse_operation_transpose,
                              rocsparse_spmv_alg_csr_lrb,
                              rocsparse_spmv_stage_preprocess),
                  rocsparse_status_success);
        EXPECT_EQ(f.run_stage(handle,
                              rocsparse_operation_transpose,
                              rocsparse_spmv_alg_csr_adaptive,
                              rocsparse_spmv_stage_compute),
                  rocsparse_status_invalid_value);
    }
}

// ---------------------------------------------------------------------------
// Adaptive partial_scale_y, grid.x clamped to 1, 2, 3 and 7 blocks.
// ---------------------------------------------------------------------------

TEST_F(CsrmvAdaptiveGrids, partial_scale_y_clamped_f32_i32)
{
    check_adaptive_partial_scale_y<float, int32_t, int32_t>(handle, true);
}

TEST_F(CsrmvAdaptiveGrids, partial_scale_y_clamped_f64_i32)
{
    check_adaptive_partial_scale_y<double, int32_t, int32_t>(handle, true);
}

TEST_F(CsrmvAdaptiveGrids, partial_scale_y_clamped_f32_i64)
{
    check_adaptive_partial_scale_y<float, int64_t, int64_t>(handle, true);
}

TEST_F(CsrmvAdaptiveGrids, partial_scale_y_clamped_f64_i64)
{
    check_adaptive_partial_scale_y<double, int64_t, int64_t>(handle, true);
}

TEST_F(CsrmvAdaptiveGrids, partial_scale_y_clamped_f32_i64_i32)
{
    check_adaptive_partial_scale_y<float, int64_t, int32_t>(handle, true);
}

TEST_F(CsrmvAdaptiveGrids, partial_scale_y_clamped_f64_i64_i32)
{
    check_adaptive_partial_scale_y<double, int64_t, int32_t>(handle, true);
}

TEST_F(CsrmvAdaptiveGrids, unclamped_grid_matches_host)
{
    check_adaptive_partial_scale_y<float, int32_t, int32_t>(handle, false);
    check_adaptive_partial_scale_y<double, int32_t, int32_t>(handle, false);
    check_adaptive_partial_scale_y<float, int64_t, int64_t>(handle, false);
    check_adaptive_partial_scale_y<double, int64_t, int64_t>(handle, false);
    check_adaptive_partial_scale_y<float, int64_t, int32_t>(handle, false);
    check_adaptive_partial_scale_y<double, int64_t, int32_t>(handle, false);
}
