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

// Sparse matrices of every format (coo, coo_aos, csr, csc, ell, bsr) built from one dense
// matrix, used to check rocsparse_sparse_to_sparse over all pairs of formats and
// rocsparse_check_spmat on every format. Converted matrices are read back, expanded to a
// dense matrix on the host and compared with the dense matrix the source was built from.
// BSR -> BSR conversions with a different block dimension or direction are also checked on
// non-square, padded and empty matrices against host BSR arrays.
// The fill mode of CSC and BSC matrices is also checked through rocsparse_Xcheck_matrix_csc
// and rocsparse_Xcheck_matrix_gebsc. The CSR-to-ELL analysis is checked against an ELL
// width whose product with the row count does not fit in int64_t, and one at the limit.

#include "unit_test_device_conv_common.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace convut;

namespace
{
    using ConvSpmat = ConvTest;

    constexpr int64_t M = 12, N = 12;

    constexpr auto fmt_coo = rocsparse_format_coo, fmt_aos = rocsparse_format_coo_aos,
                   fmt_csr = rocsparse_format_csr, fmt_csc = rocsparse_format_csc,
                   fmt_ell = rocsparse_format_ell, fmt_bsr = rocsparse_format_bsr;

    constexpr std::array s_formats = {fmt_coo, fmt_aos, fmt_csr, fmt_csc, fmt_ell, fmt_bsr};

    std::string format_name(rocsparse_format f)
    {
        constexpr std::array names = {"coo", "coo_aos", "csr", "csc", "ell", "bsr"};
        const auto           it    = std::find(s_formats.begin(), s_formats.end(), f);
        return it == s_formats.end() ? "other" : names[it - s_formats.begin()];
    }

    // Host description of a sparse matrix. For a BSR matrix rows / cols are the block
    // dimensions and nnz is the number of blocks; for an ELL matrix nnz is width * rows.
    template <typename T, typename I>
    struct HostMat
    {
        rocsparse_format     format = fmt_csr;
        rocsparse_index_base base   = base0;
        rocsparse_direction  dir    = dir_r;
        int64_t              rows = M, cols = N, nnz = 0, width = 0, bd = 1;
        std::vector<I>       ptr, ind, row;
        std::vector<T>       val;
    };

    // Dense matrix (row-major) with an irregular pattern: an empty row, rows of different
    // lengths and a full diagonal elsewhere.
    template <typename T>
    std::vector<T> make_dense()
    {
        std::vector<T> dense(M * N, T{});
        for(int64_t i = 0; i < M; ++i)
            for(int64_t j = 0; j < N && i != 7; ++j)
                if((i + 2 * j) % 5 == 0 || i == j || (i == 3 && j == 11))
                    dense[i * N + j] = make_val<T>(1 + i * N + j, i - j);
        return dense;
    }

    template <typename T, typename I>
    HostMat<T, I> build(rocsparse_format      format,
                        rocsparse_index_base  base,
                        int64_t               bd,
                        rocsparse_direction   dir,
                        const std::vector<T>& dense)
    {
        HostMat<T, I> h;
        h.format       = format;
        h.base         = base;
        h.dir          = dir;
        const I    b   = static_cast<I>(base);
        const T    z   = T{};
        const bool csc = format == fmt_csc, csx = csc || format == fmt_csr;

        if(format == fmt_ell)
        {
            h.width = 1;
            for(int64_t i = 0; i < M; ++i)
                h.width = std::max<int64_t>(
                    h.width,
                    std::count_if(&dense[i * N], &dense[i * N] + N, [&](T v) { return v != z; }));
            h.nnz = h.width * M;
            // rocSPARSE marks ELL padding with -1 for either index base
            h.ind.assign(h.nnz, static_cast<I>(-1));
            h.val.assign(h.nnz, z);
            for(int64_t i = 0; i < M; ++i)
                for(int64_t j = 0, k = 0; j < N; ++j)
                    if(dense[i * N + j] != z)
                    {
                        h.ind[i + k * M] = I(j) + b;
                        h.val[i + k * M] = dense[i * N + j];
                        ++k;
                    }
        }
        else if(format == fmt_bsr)
        {
            h.bd   = bd;
            h.rows = M / bd;
            h.cols = N / bd;
            h.ptr.push_back(b);
            for(int64_t ib = 0; ib < h.rows; ++ib)
            {
                for(int64_t jb = 0; jb < h.cols; ++jb)
                {
                    const auto at = [&](int64_t r, int64_t c) {
                        return dense[(ib * bd + r) * N + jb * bd + c];
                    };
                    bool any = false;
                    for(int64_t r = 0; r < bd; ++r)
                        for(int64_t c = 0; c < bd; ++c)
                            any = any || at(r, c) != z;
                    if(!any)
                        continue;
                    h.ind.push_back(I(jb) + b);
                    h.val.resize(h.val.size() + bd * bd, z);
                    for(int64_t r = 0; r < bd; ++r)
                        for(int64_t c = 0; c < bd; ++c)
                            h.val[(h.ind.size() - 1) * bd * bd
                                  + (dir == dir_r ? r * bd + c : c * bd + r)]
                                = at(r, c);
                }
                h.ptr.push_back(I(h.ind.size()) + b);
            }
            h.nnz = h.ind.size();
        }
        else
        {
            if(csx)
                h.ptr.push_back(b);
            for(int64_t p = 0; p < (csc ? N : M); ++p)
            {
                for(int64_t q = 0; q < (csc ? M : N); ++q)
                {
                    const int64_t i = csc ? q : p, j = csc ? p : q;
                    if(dense[i * N + j] == z)
                        continue;
                    if(format == fmt_coo)
                        h.row.push_back(I(i) + b);
                    if(csx)
                        h.ind.push_back(I(q) + b);
                    else
                    {
                        h.ind.push_back((format == fmt_coo ? I(j) : I(i)) + b);
                        if(format == fmt_aos)
                            h.ind.push_back(I(j) + b);
                    }
                    h.val.push_back(dense[i * N + j]);
                }
                if(csx)
                    h.ptr.push_back(I(h.val.size()) + b);
            }
            h.nnz = h.val.size();
        }
        return h;
    }

    // Expands a host matrix to a dense row-major M x N matrix.
    template <typename T, typename I>
    std::vector<T> to_dense(const HostMat<T, I>& h)
    {
        std::vector<T> dense(M * N, T{});
        const int64_t  b   = static_cast<int64_t>(h.base);
        const auto     put = [&](int64_t i, int64_t j, const T& v) { dense[i * N + j] = v; };
        if(h.format == fmt_coo || h.format == fmt_aos)
        {
            for(int64_t k = 0; k < h.nnz; ++k)
            {
                if(h.format == fmt_coo)
                    put(h.row[k] - b, h.ind[k] - b, h.val[k]);
                else
                    put(h.ind[2 * k] - b, h.ind[2 * k + 1] - b, h.val[k]);
            }
        }
        else if(h.format == fmt_ell)
        {
            for(int64_t i = 0; i < M; ++i)
                for(int64_t k = 0; k < h.width; ++k)
                    if(h.ind[i + k * M] - b >= 0)
                        put(i, h.ind[i + k * M] - b, h.val[i + k * M]);
        }
        else // csr, csc and bsr (bd = 1 for the first two)
        {
            const int64_t bb = h.bd * h.bd;
            for(int64_t p = 0; p < (h.format == fmt_csc ? N : h.rows); ++p)
                for(int64_t k = h.ptr[p] - b; k < h.ptr[p + 1] - b; ++k)
                    for(int64_t r = 0; r < h.bd; ++r)
                        for(int64_t c = 0; c < h.bd; ++c)
                        {
                            const T& v
                                = h.val[k * bb + (h.dir == dir_r ? r * h.bd + c : c * h.bd + r)];
                            if(h.format == fmt_csc)
                                put(h.ind[k] - b, p, v);
                            else
                                put(p * h.bd + r, (h.ind[k] - b) * h.bd + c, v);
                        }
        }
        return dense;
    }

    // Device arrays of a matrix: an upload of a host matrix, or storage large enough for
    // any conversion, filled with -7 (indices) and -99 (values) so that an entry the
    // conversion does not write (zeros of a partial BSR block, ELL padding) shows.
    template <typename T, typename I>
    struct DevMat
    {
        DevBuf<I> ptr, ind, row;
        DevBuf<T> val;

        explicit DevMat(const HostMat<T, I>& h)
            : ptr(h.ptr)
            , ind(h.ind)
            , row(h.row)
            , val(h.val)
        {
        }
        DevMat()
            : ptr(std::vector<I>(32, I(-7)))
            , ind(std::vector<I>(2 * (M * N + 16), I(-7)))
            , row(std::vector<I>(M * N + 16, I(-7)))
            , val(std::vector<T>(M * N + 16, make_val<T>(-99)))
        {
        }
    };

    template <typename T, typename I>
    rocsparse_status create_descr(const HostMat<T, I>& m, DevMat<T, I>& d, Spmat& out)
    {
        const auto it = it_of<I>();
        const auto dt = dt_of<T>();
        const auto R = m.rows, C = m.cols, Z = m.nnz;
        switch(m.format)
        {
        case fmt_coo:
            return rocsparse_create_coo_descr(&out, R, C, Z, d.row, d.ind, d.val, it, m.base, dt);
        case fmt_aos:
            return rocsparse_create_coo_aos_descr(&out, R, C, Z, d.ind, d.val, it, m.base, dt);
        case fmt_csr:
            return rocsparse_create_csr_descr(
                &out, R, C, Z, d.ptr, d.ind, d.val, it, it, m.base, dt);
        case fmt_csc:
            return rocsparse_create_csc_descr(
                &out, R, C, Z, d.ptr, d.ind, d.val, it, it, m.base, dt);
        case fmt_ell:
            return rocsparse_create_ell_descr(&out, R, C, d.ind, d.val, m.width, it, m.base, dt);
        default:
            return rocsparse_create_bsr_descr(
                &out, R, C, Z, m.dir, m.bd, d.ptr, d.ind, d.val, it, it, m.base, dt);
        }
    }

    template <typename T, typename I>
    rocsparse_status set_pointers(rocsparse_format format, DevMat<T, I>& d, Spmat& out)
    {
        switch(format)
        {
        case fmt_coo:
            return rocsparse_coo_set_pointers(out, d.row, d.ind, d.val);
        case fmt_aos:
            return rocsparse_coo_aos_set_pointers(out, d.ind, d.val);
        case fmt_csr:
            return rocsparse_csr_set_pointers(out, d.ptr, d.ind, d.val);
        case fmt_csc:
            return rocsparse_csc_set_pointers(out, d.ptr, d.ind, d.val);
        case fmt_ell:
            return rocsparse_ell_set_pointers(out, d.ind, d.val);
        default:
            return rocsparse_bsr_set_pointers(out, d.ptr, d.ind, d.val);
        }
    }

    // Descriptor metadata of an (empty) target of the given format.
    template <typename T, typename I>
    HostMat<T, I> target_meta(rocsparse_format     format,
                              rocsparse_index_base base,
                              int64_t              bd,
                              rocsparse_direction  dir,
                              const HostMat<T, I>& source)
    {
        const bool    same_bsr = source.format == fmt_bsr && source.bd == bd && source.dir == dir;
        HostMat<T, I> t;
        t.format = format;
        t.base   = base;
        t.dir    = dir;
        t.bd     = format == fmt_bsr ? bd : 1;
        t.rows   = M / t.bd;
        t.cols   = N / t.bd;
        t.width  = (format == fmt_ell && source.format == fmt_ell) ? source.width : 1;
        t.nnz    = format == fmt_ell   ? t.width * M
                   : format == fmt_bsr ? (same_bsr ? source.nnz : 1)
                                       : source.nnz;
        return t;
    }

    // ------------------------------------------------------------------
    // sparse_to_sparse
    // ------------------------------------------------------------------

    constexpr auto s2s_ana = rocsparse_sparse_to_sparse_stage_analysis;
    constexpr auto s2s_cmp = rocsparse_sparse_to_sparse_stage_compute;
    constexpr auto s2s_def = rocsparse_sparse_to_sparse_alg_default;

    // Reads the converted target back to the host.
    template <typename T, typename I>
    HostMat<T, I> read_back(const Spmat&         descr,
                            rocsparse_format     format,
                            const DevMat<T, I>&  d,
                            const HostMat<T, I>& meta)
    {
        HostMat<T, I> h   = meta;
        int64_t       nnz = 0;
        EXPECT_EQ(rocsparse_spmat_get_nnz(descr, &nnz), st_ok);
        h.nnz = nnz;
        if(format == fmt_ell)
        {
            int64_t              rows, cols, width = 0;
            void *               ind, *val;
            rocsparse_indextype  it;
            rocsparse_index_base ib;
            rocsparse_datatype   dt;
            EXPECT_EQ(rocsparse_ell_get(descr, &rows, &cols, &ind, &val, &width, &it, &ib, &dt),
                      st_ok);
            h.width = width;
            h.nnz   = width * M;
        }
        else if(format == fmt_bsr)
        {
            // The number of blocks is taken from the row pointer.
            h.ptr = d.ptr.read(M / h.bd + 1);
            h.nnz = static_cast<int64_t>(h.ptr.back()) - static_cast<int64_t>(h.base);
        }
        else if(format == fmt_csr || format == fmt_csc)
            h.ptr = d.ptr.read((format == fmt_csr ? M : N) + 1);
        const int64_t scalars = h.nnz * h.bd * h.bd;
        h.row                 = format == fmt_coo ? d.row.read(h.nnz) : std::vector<I>();
        h.ind                 = d.ind.read(format == fmt_aos ? 2 * h.nnz : h.nnz);
        h.val                 = d.val.read(scalars);
        return h;
    }

    // Analysis, then compute of one conversion; the user sets the target arrays between
    // the two stages as the API requires. Returns false on failure.
    template <typename T, typename I>
    bool convert(rocsparse_handle            handle,
                 rocsparse_const_spmat_descr source,
                 Spmat&                      target,
                 rocsparse_format            tf,
                 DevMat<T, I>&               dev)
    {
        S2sDescr s2s;
        EXPECT_EQ(rocsparse_create_sparse_to_sparse_descr(&s2s, source, target, s2s_def), st_ok);
        if(s2s.get() == nullptr)
            return false;
        // Needed by the conversions going through an intermediate CSR matrix, harmless for
        // the others.
        EXPECT_EQ(rocsparse_sparse_to_sparse_permissive(s2s), st_ok);
        for(auto stage : {s2s_ana, s2s_cmp})
        {
            size_t size = 0;
            EXPECT_EQ(
                rocsparse_sparse_to_sparse_buffer_size(handle, s2s, source, target, stage, &size),
                st_ok);
            DevBuf<char> buffer(size);
            const auto   st
                = rocsparse_sparse_to_sparse(handle, s2s, source, target, stage, size, buffer);
            EXPECT_EQ(st, st_ok);
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            if(st != st_ok)
                return false;
            if(stage == s2s_ana)
                EXPECT_EQ(set_pointers(tf, dev, target), st_ok);
        }
        return true;
    }

    // Number of bd x bd blocks that contain a nonzero (bd = 1: the nonzeros).
    template <typename T>
    int64_t count_blocks(const std::vector<T>& dense, int64_t bd)
    {
        int64_t cnt = 0;
        for(int64_t ib = 0; ib < M / bd; ++ib)
            for(int64_t jb = 0; jb < N / bd; ++jb)
            {
                bool any = false;
                for(int64_t r = 0; r < bd; ++r)
                    for(int64_t c = 0; c < bd; ++c)
                        any = any || dense[(ib * bd + r) * N + jb * bd + c] != T{};
                cnt += any;
            }
        return cnt;
    }

    struct PairCfg
    {
        rocsparse_index_base base_s;
        int64_t              bd_s;
        rocsparse_direction  dir_s;
        rocsparse_index_base base_t;
        int64_t              bd_t;
        rocsparse_direction  dir_t;
    };

    // Converts the matrix between every pair of formats and compares the result with the
    // dense matrix and the number of stored entries.
    template <typename T, typename I>
    void run_all_pairs(rocsparse_handle handle, const PairCfg& cfg)
    {
        const std::vector<T> dense = make_dense<T>();
        for(rocsparse_format sf : s_formats)
        {
            const HostMat<T, I> src = build<T, I>(sf, cfg.base_s, cfg.bd_s, cfg.dir_s, dense);
            ASSERT_EQ(to_dense(src), dense) << "builder " << format_name(sf);
            for(rocsparse_format tf : s_formats)
            {
                SCOPED_TRACE(format_name(sf) + " -> " + format_name(tf)
                             + " base=" + std::to_string(cfg.base_s) + "->"
                             + std::to_string(cfg.base_t) + " bd=" + std::to_string(cfg.bd_s) + "->"
                             + std::to_string(cfg.bd_t) + " dir=" + std::to_string(cfg.dir_s) + "->"
                             + std::to_string(cfg.dir_t));
                DevMat<T, I> dsrc(src), dtgt;
                Spmat        source, target;
                ASSERT_EQ(create_descr(src, dsrc, source), st_ok);
                const auto meta = target_meta<T, I>(tf, cfg.base_t, cfg.bd_t, cfg.dir_t, src);
                ASSERT_EQ(create_descr(meta, dtgt, target), st_ok);
                if(!convert<T, I>(handle, source, target, tf, dtgt))
                    continue;

                const auto out = read_back<T, I>(target, tf, dtgt, meta);
                EXPECT_EQ(to_dense(out), dense) << "nnz=" << out.nnz << " width=" << out.width;
                if(tf == fmt_ell)
                {
                    // Padding is column -1 with a zero value, every other column is valid.
                    for(size_t k = 0; k < out.ind.size(); ++k)
                    {
                        const int64_t col = static_cast<int64_t>(out.ind[k]);
                        if(col == -1)
                            EXPECT_EQ(out.val[k], T{}) << "ELL padding value " << k;
                        else
                            EXPECT_TRUE(col >= cfg.base_t && col < N + cfg.base_t)
                                << "ELL column " << k << " = " << col;
                    }
                }
                // A BSR source stores explicit zeros inside its blocks and the library is
                // free to keep or drop them: only a lower bound is checked then.
                int64_t expected = count_blocks(dense, tf == fmt_bsr ? cfg.bd_t : 1);
                if(tf == fmt_ell)
                {
                    expected = 1;
                    for(int64_t i = 0; i < M; ++i)
                        expected = std::max<int64_t>(
                            expected, std::count_if(&dense[i * N], &dense[i * N] + N, [](T v) {
                                return v != T{};
                            }));
                    expected *= M;
                }
                if(sf == fmt_bsr)
                    EXPECT_GE(out.nnz, expected)
                        << "stored entries of the " << format_name(tf) << " target";
                else
                    EXPECT_EQ(out.nnz, expected)
                        << "stored entries of the " << format_name(tf) << " target";
            }
        }
    }

    // Every pair of formats, including BSR -> BSR with a different block size or direction;
    // the source and the target use the same index base.
    TEST_F(ConvSpmat, SparseToSparseMatrix)
    {
        using cf = rocsparse_float_complex;
        using cd = rocsparse_double_complex;
        run_all_pairs<double, int32_t>(handle, {base0, 2, dir_r, base0, 2, dir_r});
        run_all_pairs<float, int64_t>(handle, {base1, 3, dir_c, base1, 3, dir_c});
        run_all_pairs<cf, int32_t>(handle, {base1, 4, dir_r, base1, 4, dir_r});
        run_all_pairs<cd, int64_t>(handle, {base0, 2, dir_c, base0, 2, dir_c});
        // different block size and direction
        run_all_pairs<double, int32_t>(handle, {base0, 2, dir_r, base0, 3, dir_c});
        // same block size, direction change only
        run_all_pairs<float, int32_t>(handle, {base0, 3, dir_r, base0, 3, dir_c});
        // larger block size, complex values, base one
        run_all_pairs<cf, int64_t>(handle, {base1, 4, dir_c, base1, 2, dir_r});
    }

    // The first error of the descriptor creation, the buffer size query and the analysis
    // stage of a conversion (success if there is none): a refused conversion may be
    // reported by any of them.
    rocsparse_status analysis_status(rocsparse_handle            handle,
                                     rocsparse_const_spmat_descr source,
                                     rocsparse_spmat_descr       target,
                                     bool                        permissive = false)
    {
        S2sDescr s2s;
        size_t   size = 0;
        auto     st   = rocsparse_create_sparse_to_sparse_descr(&s2s, source, target, s2s_def);
        if(st == st_ok && permissive)
            st = rocsparse_sparse_to_sparse_permissive(s2s);
        if(st == st_ok)
            st = rocsparse_sparse_to_sparse_buffer_size(
                handle, s2s, source, target, s2s_ana, &size);
        if(st == st_ok)
        {
            DevBuf<char> buffer(size);
            st = rocsparse_sparse_to_sparse(handle, s2s, source, target, s2s_ana, size, buffer);
        }
        return st;
    }

    // Runs the analysis and the compute stages of a conversion and returns the first
    // status that is not success.
    rocsparse_status sparse_to_sparse_status(rocsparse_handle            handle,
                                             rocsparse_const_spmat_descr source,
                                             rocsparse_spmat_descr       target,
                                             bool                        permissive = false)
    {
        S2sDescr s2s;
        auto     st = rocsparse_create_sparse_to_sparse_descr(&s2s, source, target, s2s_def);
        if(st == st_ok && permissive)
            st = rocsparse_sparse_to_sparse_permissive(s2s);
        for(auto stage : {s2s_ana, s2s_cmp})
        {
            size_t size = 0;
            if(st == st_ok)
                st = rocsparse_sparse_to_sparse_buffer_size(
                    handle, s2s, source, target, stage, &size);
            if(st == st_ok)
            {
                DevBuf<char> buffer(size);
                st = rocsparse_sparse_to_sparse(handle, s2s, source, target, stage, size, buffer);
            }
        }
        return st;
    }

    template <typename T, typename J>
    rocsparse_status analysis_status(rocsparse_handle     handle,
                                     const HostMat<T, J>& sm,
                                     const HostMat<T, J>& tm,
                                     bool                 permissive)
    {
        DevMat<T, J> ds(sm), dt;
        Spmat        source, target;
        EXPECT_EQ(create_descr(sm, ds, source), st_ok);
        EXPECT_EQ(create_descr(tm, dt, target), st_ok);
        return analysis_status(handle, source, target, permissive);
    }

    // The source and the target descriptor must use the same index base, and conversions
    // that need an intermediate CSR matrix are refused unless the descriptor is made
    // permissive. The header does not document the status of a refused conversion.
    TEST_F(ConvSpmat, SparseToSparseRefused)
    {
        const auto dense = make_dense<double>();
        for(rocsparse_format sf : s_formats)
            for(rocsparse_format tf : s_formats)
            {
                SCOPED_TRACE(format_name(sf) + " -> " + format_name(tf));
                const auto src = build<double, int32_t>(sf, base0, 2, dir_r, dense);
                const auto tgt = target_meta<double, int32_t>(tf, base1, 2, dir_r, src);
                EXPECT_REJECTED((analysis_status<double, int32_t>(handle, src, tgt, true)));
            }
        const auto src = build<double, int32_t>(fmt_coo, base0, 2, dir_r, dense);
        const auto tgt = target_meta<double, int32_t>(fmt_ell, base0, 2, dir_r, src);
        EXPECT_REJECTED((analysis_status<double, int32_t>(handle, src, tgt, false)));
    }

    // Blocked ELL is documented as not supported by sparse_to_sparse, in either
    // direction. The header does not say which status is returned: only an error is
    // required.
    TEST_F(ConvSpmat, SparseToSparseBellNotImplemented)
    {
        using T = float;
        using I = int32_t;
        DevBuf<I>  bell_ind(M * N);
        DevBuf<T>  bell_val(M * N);
        const auto dense     = make_dense<T>();
        const auto status_of = [&](rocsparse_const_spmat_descr s, rocsparse_spmat_descr t) {
            return analysis_status(handle, s, t);
        };
        const auto make_bell = [&](Spmat& out) {
            ASSERT_EQ(rocsparse_create_bell_descr(
                          &out, M, N, dir_r, 2, 2, bell_ind, bell_val, i32, base0, f32),
                      st_ok);
        };
        Spmat b0, b1;
        make_bell(b0);
        make_bell(b1);
        EXPECT_REJECTED(status_of(b0, b1));
        for(rocsparse_format f : s_formats)
        {
            SCOPED_TRACE("format " + format_name(f));
            const auto   h = build<T, I>(f, base0, 2, dir_r, dense);
            DevMat<T, I> dev(h);
            Spmat        other;
            ASSERT_EQ(create_descr(h, dev, other), st_ok);
            EXPECT_REJECTED(status_of(other, b0));
            EXPECT_REJECTED(status_of(b0, other));
        }
    }

    // The width kernel reads only the rows + 1 row pointers, so two rows whose pointers
    // differ by 2^62 give an ELL width of 2^62 and rows * width = 2^63 without any column
    // or value array. The analysis must reject it before it writes the width or the
    // number of entries of the target.
    TEST_F(ConvSpmat, CsrToEllWidthOverflow)
    {
        constexpr int64_t big = int64_t(1) << 62;
        constexpr auto    i64 = rocsparse_indextype_i64;
        DevBuf<int64_t>   d_ptr(std::vector<int64_t>{0, big, big});

        Spmat source, target;
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &source, 2, 2, 0, d_ptr, nullptr, nullptr, i64, i64, base0, f32),
                  st_ok);
        ASSERT_EQ(rocsparse_create_ell_descr(&target, 2, 2, nullptr, nullptr, 0, i64, base0, f32),
                  st_ok);

        EXPECT_EQ(analysis_status(handle, source, target), st_size);

        int64_t rows = 0, cols = 0, nnz = 717;
        ASSERT_EQ(rocsparse_spmat_get_size(target, &rows, &cols, &nnz), st_ok);
        EXPECT_EQ(rows, 2);
        EXPECT_EQ(cols, 2);
        EXPECT_EQ(nnz, 0);

        nnz = 717;
        EXPECT_EQ(rocsparse_spmat_get_nnz(target, &nnz), st_ok);
        EXPECT_EQ(nnz, 0);

        void*                col_ind   = nullptr;
        void*                val       = nullptr;
        int64_t              ell_width = 717;
        rocsparse_indextype  idx_type;
        rocsparse_index_base idx_base;
        rocsparse_datatype   data_type;
        ASSERT_EQ(
            rocsparse_ell_get(
                target, &rows, &cols, &col_ind, &val, &ell_width, &idx_type, &idx_base, &data_type),
            st_ok);
        EXPECT_EQ(ell_width, 0);
    }

    // One row with pointers {0, 2^62} gives rows * width = 2^62, which fits. rows equals
    // INT64_MAX / width, the boundary of the overflow check, so the analysis must accept it.
    TEST_F(ConvSpmat, CsrToEllWidthAtLimit)
    {
        constexpr int64_t big = int64_t(1) << 62;
        constexpr auto    i64 = rocsparse_indextype_i64;
        DevBuf<int64_t>   d_ptr(std::vector<int64_t>{0, big});

        Spmat source, target;
        ASSERT_EQ(rocsparse_create_csr_descr(
                      &source, 1, 2, 0, d_ptr, nullptr, nullptr, i64, i64, base0, f32),
                  st_ok);
        ASSERT_EQ(rocsparse_create_ell_descr(&target, 1, 2, nullptr, nullptr, 0, i64, base0, f32),
                  st_ok);

        EXPECT_EQ(analysis_status(handle, source, target), st_ok);

        int64_t rows = 0, cols = 0, nnz = 717;
        ASSERT_EQ(rocsparse_spmat_get_size(target, &rows, &cols, &nnz), st_ok);
        EXPECT_EQ(rows, 1);
        EXPECT_EQ(cols, 2);
        EXPECT_EQ(nnz, big);

        nnz = 717;
        EXPECT_EQ(rocsparse_spmat_get_nnz(target, &nnz), st_ok);
        EXPECT_EQ(nnz, big);

        void*                col_ind   = nullptr;
        void*                val       = nullptr;
        int64_t              ell_width = 717;
        rocsparse_indextype  idx_type;
        rocsparse_index_base idx_base;
        rocsparse_datatype   data_type;
        ASSERT_EQ(
            rocsparse_ell_get(
                target, &rows, &cols, &col_ind, &val, &ell_width, &idx_type, &idx_base, &data_type),
            st_ok);
        EXPECT_EQ(ell_width, big);
    }

    template <typename I>
    struct HostBsr
    {
        std::vector<I>      ptr, ind;
        std::vector<double> val;
    };

    // BSR arrays with index base `base` of the row-major m x n matrix `dense` with bd x bd
    // blocks: the blocks holding an entry for which `stored` is set, in row order, zero
    // padded past the matrix edge.
    template <typename I>
    HostBsr<I> to_bsr(const std::vector<double>& dense,
                      const std::vector<bool>&   stored,
                      int64_t                    m,
                      int64_t                    n,
                      int64_t                    bd,
                      rocsparse_direction        dir,
                      rocsparse_index_base       base)
    {
        const auto in = [&](int64_t i, int64_t j) { return i < m && j < n; };
        HostBsr<I> h;
        h.ptr.push_back(static_cast<I>(base));
        for(int64_t ib = 0; ib < (m + bd - 1) / bd; ++ib)
        {
            for(int64_t jb = 0; jb < (n + bd - 1) / bd; ++jb)
            {
                bool any = false;
                for(int64_t k = 0; k < bd * bd; ++k)
                {
                    const int64_t i = ib * bd + k / bd, j = jb * bd + k % bd;
                    any = any || (in(i, j) && stored[i * n + j]);
                }
                if(!any)
                    continue;
                h.ind.push_back(static_cast<I>(jb + static_cast<I>(base)));
                for(int64_t k = 0; k < bd * bd; ++k)
                {
                    const int64_t i = ib * bd + (dir == dir_r ? k / bd : k % bd);
                    const int64_t j = jb * bd + (dir == dir_r ? k % bd : k / bd);
                    h.val.push_back(in(i, j) ? dense[i * n + j] : 0.0);
                }
            }
            h.ptr.push_back(static_cast<I>(h.ind.size()) + static_cast<I>(base));
        }
        return h;
    }

    // An m x n source matrix in bd_s x bd_s blocks, converted to BSR targets with every
    // other block dimension from 1 to 4 and either direction, from a source descriptor
    // and from a const source descriptor. The source blocks hold zeros, and blocks past
    // the matrix edge pad the source. The library currently keeps both as stored
    // entries, so the target holds every block that overlaps a source block; this test
    // pins that behaviour, while run_all_pairs only checks a lower bound. A target block
    // grid covers the padded source. The target arrays must be the host BSR arrays of the
    // padded source. A change of layout needs permissive mode; 1 x 1 blocks with another
    // direction are a plain copy.
    template <typename I>
    void sparse_to_sparse_bsr_reblock(rocsparse_handle     handle,
                                      int64_t              m,
                                      int64_t              n,
                                      int64_t              bd_s,
                                      rocsparse_direction  dir_s,
                                      rocsparse_index_base base)
    {
        const auto          itype = it_of<I>();
        std::vector<double> dense(m * n, 0.0);
        std::vector<bool>   nonzero(m * n, false);
        for(int64_t i = 0; i < m; ++i)
            for(int64_t j = 0; j < n; ++j)
                if(j + 1 >= i && (i + 2 * j) % 5 != 0)
                {
                    dense[i * n + j]   = static_cast<double>(i * n + j + 1);
                    nonzero[i * n + j] = true;
                }
        const HostBsr<I> src    = to_bsr<I>(dense, nonzero, m, n, bd_s, dir_s, base);
        const int64_t    mb_s   = (m + bd_s - 1) / bd_s;
        const int64_t    nb_s   = (n + bd_s - 1) / bd_s;
        const int64_t    nnzb_s = static_cast<int64_t>(src.ind.size());

        // The padded source and its stored entries, as the intermediate CSR matrix holds them.
        const int64_t       pm = mb_s * bd_s, pn = nb_s * bd_s;
        std::vector<double> pdense(pm * pn, 0.0);
        std::vector<bool>   pstored(pm * pn, false);
        for(int64_t ib = 0; ib < mb_s; ++ib)
            for(I p = src.ptr[ib] - base; p < src.ptr[ib + 1] - base; ++p)
                for(int64_t k = 0; k < bd_s * bd_s; ++k)
                {
                    const int64_t i = ib * bd_s + (dir_s == dir_r ? k / bd_s : k % bd_s);
                    const int64_t j
                        = (src.ind[p] - base) * bd_s + (dir_s == dir_r ? k % bd_s : k / bd_s);
                    pdense[i * pn + j]  = src.val[p * bd_s * bd_s + k];
                    pstored[i * pn + j] = true;
                }

        DevBuf<I>      s_ptr(src.ptr), s_ind(src.ind);
        DevBuf<double> s_val(src.val);
        for(int64_t bd = 1; bd <= 4; ++bd)
        {
            for(auto [dir, const_source] : {std::pair{dir_r, false},
                                            std::pair{dir_c, false},
                                            std::pair{dir_r, true},
                                            std::pair{dir_c, true}})
            {
                if(bd == bd_s && dir == dir_s)
                    continue;
                SCOPED_TRACE("bd " + std::to_string(bd) + " dir " + std::to_string(dir)
                             + (const_source ? " const source" : ""));
                const bool     reblock = bd != bd_s || (bd_s > 1 && dir != dir_s);
                const auto     want    = to_bsr<I>(pdense, pstored, pm, pn, bd, dir, base);
                const int64_t  mb      = (pm + bd - 1) / bd;
                const int64_t  nb      = (pn + bd - 1) / bd;
                const int64_t  cap     = static_cast<int64_t>(want.ind.size()) + 4;
                DevBuf<I>      t_ptr(std::vector<I>(mb + 1 + 4, -7));
                DevBuf<I>      t_ind(std::vector<I>(cap, -7));
                DevBuf<double> t_val(std::vector<double>(cap * bd * bd, -7.0));
                Spmat          mutable_source, target;
                ConstSpmat     const_source_descr;
                if(const_source)
                    ASSERT_EQ(rocsparse_create_const_bsr_descr(&const_source_descr,
                                                               mb_s,
                                                               nb_s,
                                                               nnzb_s,
                                                               dir_s,
                                                               bd_s,
                                                               s_ptr,
                                                               s_ind,
                                                               s_val,
                                                               itype,
                                                               itype,
                                                               base,
                                                               f64),
                              st_ok);
                else
                    ASSERT_EQ(rocsparse_create_bsr_descr(&mutable_source,
                                                         mb_s,
                                                         nb_s,
                                                         nnzb_s,
                                                         dir_s,
                                                         bd_s,
                                                         s_ptr,
                                                         s_ind,
                                                         s_val,
                                                         itype,
                                                         itype,
                                                         base,
                                                         f64),
                              st_ok);
                const rocsparse_const_spmat_descr source
                    = const_source ? const_source_descr.get() : mutable_source.get();
                ASSERT_EQ(
                    rocsparse_create_bsr_descr(
                        &target, mb, nb, 1, dir, bd, t_ptr, t_ind, t_val, itype, itype, base, f64),
                    st_ok);
                if(reblock)
                    EXPECT_EQ(analysis_status(handle, source, target),
                              rocsparse_status_not_implemented);
                S2sDescr s2s;
                ASSERT_EQ(rocsparse_create_sparse_to_sparse_descr(&s2s, source, target, s2s_def),
                          st_ok);
                if(reblock)
                    ASSERT_EQ(rocsparse_sparse_to_sparse_permissive(s2s), st_ok);
                for(auto stage : {s2s_ana, s2s_cmp})
                {
                    size_t size = 0;
                    ASSERT_EQ(rocsparse_sparse_to_sparse_buffer_size(
                                  handle, s2s, source, target, stage, &size),
                              st_ok);
                    DevBuf<char> buffer(size);
                    ASSERT_EQ(rocsparse_sparse_to_sparse(
                                  handle, s2s, source, target, stage, size, buffer),
                              st_ok);
                    if(stage == s2s_ana)
                        ASSERT_EQ(rocsparse_bsr_set_pointers(target, t_ptr, t_ind, t_val), st_ok);
                }
                ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
                int64_t t_mb = -1, t_nb = -1, t_nnzb = -1;
                EXPECT_EQ(rocsparse_spmat_get_size(target, &t_mb, &t_nb, &t_nnzb), st_ok);
                EXPECT_EQ(t_nnzb, static_cast<int64_t>(want.ind.size()));
                // Nothing is written past the target entries.
                std::vector<I>      want_ptr = want.ptr;
                std::vector<I>      want_ind = want.ind;
                std::vector<double> want_val = want.val;
                want_ptr.resize(mb + 1 + 4, -7);
                want_ind.resize(cap, -7);
                want_val.resize(cap * bd * bd, -7.0);
                EXPECT_EQ(t_ptr.read(), want_ptr);
                EXPECT_EQ(t_ind.read(), want_ind);
                EXPECT_EQ(t_val.read(), want_val);
            }
        }
    }

    TEST_F(ConvSpmat, SparseToSparseBsrReblock)
    {
        {
            SCOPED_TRACE("4 x 4, i32, base 0, 2 x 2 row-major source");
            sparse_to_sparse_bsr_reblock<int32_t>(handle, 4, 4, 2, dir_r, base0);
        }
        {
            SCOPED_TRACE("4 x 4, i64, base 1, 2 x 2 column-major source");
            sparse_to_sparse_bsr_reblock<int64_t>(handle, 4, 4, 2, dir_c, base1);
        }
        {
            SCOPED_TRACE("4 x 6, i32, base 1, 2 x 2 column-major source");
            sparse_to_sparse_bsr_reblock<int32_t>(handle, 4, 6, 2, dir_c, base1);
        }
        {
            SCOPED_TRACE("4 x 4, i64, base 0, 3 x 3 row-major source padded to 6 x 6");
            sparse_to_sparse_bsr_reblock<int64_t>(handle, 4, 4, 3, dir_r, base0);
        }
        {
            SCOPED_TRACE("5 x 7, i32, base 0, 1 x 1 source");
            sparse_to_sparse_bsr_reblock<int32_t>(handle, 5, 7, 1, dir_r, base0);
        }
        {
            SCOPED_TRACE("4 x 4, i32, base 0, 2 x 2 row-major source, device pointer mode");
            PointerModeScope device_mode(handle, rocsparse_pointer_mode_device);
            sparse_to_sparse_bsr_reblock<int32_t>(handle, 4, 4, 2, dir_r, base0);
        }
    }

    // The conversions do not return scalars to the caller, so the pointer mode of the handle
    // does not change them. Every pair of formats, including CSR -> BSR and BSR -> BSR with
    // another block size and direction, in device pointer mode.
    TEST_F(ConvSpmat, SparseToSparseMatrixDevicePointerMode)
    {
        PointerModeScope device_mode(handle, rocsparse_pointer_mode_device);
        run_all_pairs<double, int32_t>(handle, {base0, 2, dir_r, base0, 3, dir_c});
    }

    // A BSR -> BSR conversion with another block dimension keeps the index and value types:
    // a 32-bit to 64-bit change of both index types or of the column index type only, or a
    // double to float value change with both value arrays set, returns
    // rocsparse_status_not_implemented, also in permissive mode.
    TEST_F(ConvSpmat, SparseToSparseBsrReblockTypes)
    {
        const std::vector<double> val = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        DevBuf<int32_t>           s_ptr(std::vector<int32_t>{0, 2, 3});
        DevBuf<int64_t>           s_ptr64(std::vector<int64_t>{0, 2, 3});
        DevBuf<int32_t>           s_ind(std::vector<int32_t>{0, 1, 1});
        DevBuf<double>            s_val(val);
        DevBuf<int64_t>           t_ptr64(5), t_ind64(16);
        DevBuf<int32_t>           t_ptr32(5), t_ind32(16);
        DevBuf<double>            t_val64(16);
        DevBuf<float>             t_val32(16);
        enum Change
        {
            both_indices,
            column_indices,
            values
        };
        for(Change change : {both_indices, column_indices, values})
        {
            SCOPED_TRACE(change == both_indices     ? "i32/i32 -> i64/i64 indices"
                         : change == column_indices ? "i64/i32 -> i64/i64 indices"
                                                    : "f64 -> f32 values");
            const bool index_change = change != values;
            Spmat      source, target;
            if(change == column_indices)
                ASSERT_EQ(
                    rocsparse_create_bsr_descr(
                        &source, 2, 2, 3, dir_r, 2, s_ptr64, s_ind, s_val, i64, i32, base0, f64),
                    st_ok);
            else
                ASSERT_EQ(
                    rocsparse_create_bsr_descr(
                        &source, 2, 2, 3, dir_r, 2, s_ptr, s_ind, s_val, i32, i32, base0, f64),
                    st_ok);
            if(index_change)
                ASSERT_EQ(rocsparse_create_bsr_descr(&target,
                                                     4,
                                                     4,
                                                     0,
                                                     dir_r,
                                                     1,
                                                     t_ptr64,
                                                     t_ind64,
                                                     t_val64,
                                                     i64,
                                                     i64,
                                                     base0,
                                                     f64),
                          st_ok);
            else
                ASSERT_EQ(rocsparse_create_bsr_descr(&target,
                                                     4,
                                                     4,
                                                     0,
                                                     dir_r,
                                                     1,
                                                     t_ptr32,
                                                     t_ind32,
                                                     t_val32,
                                                     i32,
                                                     i32,
                                                     base0,
                                                     f32),
                          st_ok);
            EXPECT_EQ(analysis_status(handle, source, target, true),
                      rocsparse_status_not_implemented);
        }
    }

    // A re-block of a source with a block dimension larger than 256, or with i8, u8, u32,
    // f16 or bf16 values, returns rocsparse_status_not_implemented in permissive mode. The
    // intermediate CSR matrix of the large cases would not fit in device memory, so the
    // status shows that the conversion is refused before the intermediate is allocated.
    TEST_F(ConvSpmat, SparseToSparseBsrReblockUnsupported)
    {
        DevBuf<int64_t> ptr(std::vector<int64_t>{0, 1}), ind(std::vector<int64_t>{0});
        DevBuf<double>  val(std::vector<double>(300 * 300, 1.0));
        struct Case
        {
            const char*        what;
            int64_t            mb_s, nnzb, bd_s, bd;
            rocsparse_datatype type;
        };
        const int64_t big     = int64_t(1) << 15;
        const Case    cases[] = {
            {"one 300 x 300 block", 1, 1, 300, 1, f64},
            {"one 50000 x 50000 block", 1, 1, 50000, 1, f64},
            {"2^30 2 x 2 i8 blocks", big, big * big, 2, 4, rocsparse_datatype_i8_r},
            {"2^30 2 x 2 u8 blocks", big, big * big, 2, 4, rocsparse_datatype_u8_r},
            {"2^30 2 x 2 u32 blocks", big, big * big, 2, 4, rocsparse_datatype_u32_r},
            {"2^30 2 x 2 f16 blocks", big, big * big, 2, 4, rocsparse_datatype_f16_r},
            {"2^30 2 x 2 bf16 blocks", big, big * big, 2, 4, rocsparse_datatype_bf16_r},
        };
        for(const Case& c : cases)
        {
            SCOPED_TRACE(c.what);
            const int64_t mb = (c.mb_s * c.bd_s + c.bd - 1) / c.bd;
            Spmat         source, target;
            ASSERT_EQ(rocsparse_create_bsr_descr(&source,
                                                 c.mb_s,
                                                 c.mb_s,
                                                 c.nnzb,
                                                 dir_r,
                                                 c.bd_s,
                                                 ptr,
                                                 ind,
                                                 val,
                                                 i64,
                                                 i64,
                                                 base0,
                                                 c.type),
                      st_ok);
            ASSERT_EQ(rocsparse_create_bsr_descr(
                          &target, mb, mb, 1, dir_r, c.bd, ptr, ind, val, i64, i64, base0, c.type),
                      st_ok);
            EXPECT_EQ(analysis_status(handle, source, target, true),
                      rocsparse_status_not_implemented);
        }
    }

    // A 4 x 4 matrix in 2 x 2 blocks (0,0), (0,1) and (1,1), converted to a BSR target with
    // 1 x 1 blocks that declares the same 2 x 2 block grid, or 4 block rows and 2 block
    // columns: the target cannot hold the matrix, so the conversion returns
    // rocsparse_status_invalid_size, also without permissive mode, and the target arrays
    // are not written.
    TEST_F(ConvSpmat, SparseToSparseBsrTargetTooSmall)
    {
        constexpr int64_t          mb = 2, nnzb = 3, pad = 64;
        const std::vector<double>  val = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        DevBuf<int32_t>            s_ptr(std::vector<int32_t>{0, 2, 3});
        DevBuf<int32_t>            s_ind(std::vector<int32_t>{0, 1, 1});
        DevBuf<double>             s_val(val);
        const std::vector<int32_t> guard_i(2 * mb + 1 + pad, -7);
        const std::vector<double>  guard_v(nnzb + pad, -7.0);
        for(auto [permissive, t_mb] : {std::pair{false, mb},
                                       std::pair{true, mb},
                                       std::pair{false, 2 * mb},
                                       std::pair{true, 2 * mb}})
        {
            SCOPED_TRACE("permissive " + std::to_string(permissive) + " target block rows "
                         + std::to_string(t_mb));
            DevBuf<int32_t> t_ptr(guard_i), t_ind(guard_i);
            DevBuf<double>  t_val(guard_v);
            Spmat           source, target;
            ASSERT_EQ(
                rocsparse_create_bsr_descr(
                    &source, mb, mb, nnzb, dir_r, 2, s_ptr, s_ind, s_val, i32, i32, base0, f64),
                st_ok);
            ASSERT_EQ(
                rocsparse_create_bsr_descr(
                    &target, t_mb, mb, nnzb, dir_r, 1, t_ptr, t_ind, t_val, i32, i32, base0, f64),
                st_ok);
            EXPECT_EQ(sparse_to_sparse_status(handle, source, target, permissive), st_size);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            EXPECT_EQ(t_ptr.read(), guard_i);
            EXPECT_EQ(t_ind.read(), guard_i);
            EXPECT_EQ(t_val.read(), guard_v);
        }
    }

    // A BSR source without blocks, with null column and value arrays, converted to a BSR
    // target with another block direction or block dimension: no permissive mode is
    // needed, the target has no blocks and its row pointer holds the index base. A target
    // block grid that does not cover the source still returns
    // rocsparse_status_invalid_size.
    TEST_F(ConvSpmat, SparseToSparseBsrEmptySource)
    {
        struct Case
        {
            const char*          what;
            int64_t              mb_s, nb_s, bd_s, mb, nb, bd;
            rocsparse_direction  dir;
            rocsparse_index_base base;
            rocsparse_status     want;
        };
        const Case cases[] = {
            {"4 x 4, direction only", 2, 2, 2, 2, 2, 2, dir_c, base0, st_ok},
            {"4 x 6, 2 x 2 to 3 x 3 blocks", 2, 3, 2, 2, 2, 3, dir_r, base1, st_ok},
            {"0 x 4, 2 x 2 to 1 x 1 blocks", 0, 2, 2, 0, 4, 1, dir_r, base1, st_ok},
            {"0 x 4, target block columns too few", 0, 2, 2, 0, 2, 1, dir_r, base0, st_size},
        };
        for(const Case& c : cases)
        {
            SCOPED_TRACE(c.what);
            const int32_t        b = static_cast<int32_t>(c.base);
            DevBuf<int32_t>      s_ptr(std::vector<int32_t>(c.mb_s + 1, b));
            std::vector<int32_t> want_ptr(c.mb + 1 + 4, -7);
            DevBuf<int32_t>      t_ptr(want_ptr);
            Spmat                source, target;
            ASSERT_EQ(rocsparse_create_bsr_descr(&source,
                                                 c.mb_s,
                                                 c.nb_s,
                                                 0,
                                                 dir_r,
                                                 c.bd_s,
                                                 s_ptr,
                                                 nullptr,
                                                 nullptr,
                                                 i32,
                                                 i32,
                                                 c.base,
                                                 f64),
                      st_ok);
            ASSERT_EQ(rocsparse_create_bsr_descr(&target,
                                                 c.mb,
                                                 c.nb,
                                                 0,
                                                 c.dir,
                                                 c.bd,
                                                 t_ptr,
                                                 nullptr,
                                                 nullptr,
                                                 i32,
                                                 i32,
                                                 c.base,
                                                 f64),
                      st_ok);
            EXPECT_EQ(sparse_to_sparse_status(handle, source, target, false), c.want);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            if(c.want == st_ok)
            {
                int64_t t_mb = -1, t_nb = -1, t_nnzb = -1;
                EXPECT_EQ(rocsparse_spmat_get_size(target, &t_mb, &t_nb, &t_nnzb), st_ok);
                EXPECT_EQ(t_nnzb, 0);
                std::fill(want_ptr.begin(), want_ptr.begin() + c.mb + 1, b);
            }
            EXPECT_EQ(t_ptr.read(), want_ptr);
        }
    }

    // The intermediate CSR matrix of a re-block keeps the source index types: with 32-bit
    // column indices, a matrix with more than 2^31 - 1 columns, and with 32-bit row
    // offsets, more than 2^31 - 1 stored entries, return rocsparse_status_type_mismatch in
    // the analysis buffer size stage, before the source arrays are read. The stored entry
    // limit is checked both by the re-block and by every conversion through an intermediate
    // CSR matrix, before the intermediate is allocated: the second case pins the status,
    // not which of the two checks returns it.
    TEST_F(ConvSpmat, SparseToSparseBsrReblock32BitLimits)
    {
        DevBuf<int32_t> ptr(4), ind(4);
        DevBuf<double>  val(16);
        {
            SCOPED_TRACE("2 x 2^31 matrix in 2 x 2 blocks to 4 x 4 blocks");
            Spmat source, target;
            ASSERT_EQ(
                rocsparse_create_bsr_descr(
                    &source, 1, int64_t(1) << 30, 1, dir_r, 2, ptr, ind, val, i32, i32, base0, f64),
                st_ok);
            ASSERT_EQ(
                rocsparse_create_bsr_descr(
                    &target, 1, int64_t(1) << 29, 1, dir_r, 4, ptr, ind, val, i32, i32, base0, f64),
                st_ok);
            EXPECT_EQ(analysis_status(handle, source, target, true),
                      rocsparse_status_type_mismatch);
        }
        {
            SCOPED_TRACE("2^29 + 1 2 x 2 blocks to 4 x 4 blocks");
            const int64_t mb = int64_t(1) << 15;
            Spmat         source, target;
            ASSERT_EQ(rocsparse_create_bsr_descr(&source,
                                                 mb,
                                                 mb,
                                                 (int64_t(1) << 29) + 1,
                                                 dir_r,
                                                 2,
                                                 ptr,
                                                 ind,
                                                 val,
                                                 i32,
                                                 i32,
                                                 base0,
                                                 f64),
                      st_ok);
            ASSERT_EQ(
                rocsparse_create_bsr_descr(
                    &target, mb / 2, mb / 2, 1, dir_r, 4, ptr, ind, val, i32, i32, base0, f64),
                st_ok);
            EXPECT_EQ(analysis_status(handle, source, target, true),
                      rocsparse_status_type_mismatch);
        }
    }

    // A re-block of a source and a target whose matrix type, fill mode and diagonal type
    // are not the defaults gives the same arrays as with the default attributes. Unsorted
    // storage returns rocsparse_status_not_implemented.
    TEST_F(ConvSpmat, SparseToSparseBsrReblockAttributes)
    {
        const std::vector<double> val = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
        DevBuf<int32_t>           s_ptr(std::vector<int32_t>{0, 2, 3});
        DevBuf<int32_t>           s_ind(std::vector<int32_t>{0, 1, 1});
        DevBuf<double>            s_val(val);
        struct Result
        {
            rocsparse_status     st = st_ok;
            std::vector<int32_t> ptr, ind;
            std::vector<double>  val;
        };
        const auto run = [&](bool attributes, rocsparse_storage_mode storage) {
            Result          r;
            DevBuf<int32_t> t_ptr(5), t_ind(12);
            DevBuf<double>  t_val(12);
            Spmat           source, target;
            EXPECT_EQ(rocsparse_create_bsr_descr(
                          &source, 2, 2, 3, dir_r, 2, s_ptr, s_ind, s_val, i32, i32, base0, f64),
                      st_ok);
            EXPECT_EQ(rocsparse_create_bsr_descr(
                          &target, 4, 4, 12, dir_r, 1, t_ptr, t_ind, t_val, i32, i32, base0, f64),
                      st_ok);
            const rocsparse_matrix_type type = rocsparse_matrix_type_triangular;
            const rocsparse_fill_mode   fill = rocsparse_fill_mode_upper;
            const rocsparse_diag_type   diag = rocsparse_diag_type_unit;
            for(rocsparse_spmat_descr d : {source.get(), target.get()})
            {
                if(attributes)
                {
                    EXPECT_EQ(rocsparse_spmat_set_attribute(
                                  d, rocsparse_spmat_matrix_type, &type, sizeof(type)),
                              st_ok);
                    EXPECT_EQ(rocsparse_spmat_set_attribute(
                                  d, rocsparse_spmat_fill_mode, &fill, sizeof(fill)),
                              st_ok);
                    EXPECT_EQ(rocsparse_spmat_set_attribute(
                                  d, rocsparse_spmat_diag_type, &diag, sizeof(diag)),
                              st_ok);
                }
                EXPECT_EQ(rocsparse_spmat_set_attribute(
                              d, rocsparse_spmat_storage_mode, &storage, sizeof(storage)),
                          st_ok);
            }
            r.st = sparse_to_sparse_status(handle, source, target, true);
            EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
            r.ptr = t_ptr.read();
            r.ind = t_ind.read();
            r.val = t_val.read();
            return r;
        };
        const Result plain = run(false, rocsparse_storage_mode_sorted);
        ASSERT_EQ(plain.st, st_ok);
        const Result with = run(true, rocsparse_storage_mode_sorted);
        EXPECT_EQ(with.st, st_ok);
        EXPECT_EQ(with.ptr, plain.ptr);
        EXPECT_EQ(with.ind, plain.ind);
        EXPECT_EQ(with.val, plain.val);
        EXPECT_EQ(run(false, rocsparse_storage_mode_unsorted).st, rocsparse_status_not_implemented);
    }

    // ------------------------------------------------------------------
    // check_spmat
    // ------------------------------------------------------------------

    struct Attributes
    {
        rocsparse_matrix_type  type    = rocsparse_matrix_type_general;
        rocsparse_fill_mode    fill    = rocsparse_fill_mode_lower;
        rocsparse_storage_mode storage = rocsparse_storage_mode_sorted;
    };

    constexpr auto chk_size = rocsparse_check_spmat_stage_buffer_size;
    constexpr auto chk_cmp  = rocsparse_check_spmat_stage_compute;

    // Runs both stages of rocsparse_check_spmat; returns the status of the compute stage
    // and the reported data status.
    rocsparse_status run_check(rocsparse_handle       handle,
                               rocsparse_spmat_descr  descr,
                               const Attributes&      at,
                               rocsparse_data_status* ds)
    {
        const auto set = [&](rocsparse_spmat_attribute a, const auto& v) {
            EXPECT_EQ(rocsparse_spmat_set_attribute(descr, a, &v, sizeof(v)), st_ok);
        };
        set(rocsparse_spmat_matrix_type, at.type);
        set(rocsparse_spmat_fill_mode, at.fill);
        set(rocsparse_spmat_storage_mode, at.storage);
        size_t size = 0;
        auto   st   = rocsparse_check_spmat(handle, descr, ds, chk_size, &size, nullptr);
        if(st != st_ok)
            return st;
        DevBuf<char> temp(size);
        st = rocsparse_check_spmat(handle, descr, ds, chk_cmp, &size, temp);
        EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
        return st;
    }

    template <typename T, typename I>
    rocsparse_data_status
        check_matrix(rocsparse_handle handle, const HostMat<T, I>& h, const Attributes& at = {})
    {
        DevMat<T, I> d(h);
        Spmat        descr;
        EXPECT_EQ(create_descr(h, d, descr), st_ok);
        auto ds = bad_ds; // a value that no check reports
        EXPECT_EQ(run_check(handle, descr, at, &ds), st_ok);
        return ds;
    }

    enum class Defect
    {
        nan,
        inf,
        out_of_range,
        offsets,
        duplicate,
        unsorted
    };

    constexpr std::array<rocsparse_data_status, 6> s_defect_status
        = {rocsparse_data_status_nan,
           rocsparse_data_status_inf,
           rocsparse_data_status_invalid_index,
           rocsparse_data_status_invalid_offset_ptr,
           rocsparse_data_status_duplicate_entry,
           rocsparse_data_status_invalid_sorting};

    // Applies one defect to a matrix.
    template <typename T, typename I>
    void apply_defect(HostMat<T, I>& h, Defect defect)
    {
        const I b   = static_cast<I>(h.base);
        auto&   idx = h.ind;
        switch(defect)
        {
        case Defect::nan:
        case Defect::inf:
            h.val[3] = make_special<T>(defect == Defect::nan);
            break;
        case Defect::out_of_range:
            if(h.format == fmt_coo)
                h.row[0] = I(M) + b;
            else
                idx[0] = I(h.format == fmt_csc ? M : h.format == fmt_bsr ? h.cols : N) + b;
            break;
        case Defect::offsets: // the pointer of the third row / column drops below the previous one
            h.ptr[3] = h.ptr[2] - 1;
            break;
        case Defect::duplicate: // the first two entries of the first row / column become identical
            idx[1] = idx[0];
            break;
        case Defect::unsorted:
            std::swap(idx[0], idx[1]);
            break;
        }
    }

    // Every format of the given type and index type is accepted (both bases, both block
    // directions), and each malformed matrix, with exactly one defect, reports the
    // matching data status.
    template <typename T, typename I>
    void check_formats(rocsparse_handle handle, rocsparse_index_base defect_base)
    {
        const auto dense = make_dense<T>();
        for(rocsparse_format f : {fmt_coo, fmt_csr, fmt_csc, fmt_ell, fmt_bsr})
            for(rocsparse_index_base base : {base0, base1})
                for(rocsparse_direction dir : {dir_r, dir_c})
                {
                    if(f != fmt_bsr && dir == dir_c)
                        continue;
                    SCOPED_TRACE(format_name(f) + " base=" + std::to_string(base)
                                 + " dir=" + std::to_string(dir));
                    EXPECT_EQ((check_matrix<T, I>(handle, build<T, I>(f, base, 3, dir, dense))),
                              rocsparse_data_status_success);
                }

        using D = Defect;
        const std::vector<D> all
            = {D::nan, D::inf, D::out_of_range, D::offsets, D::duplicate, D::unsorted};
        const std::vector<std::pair<rocsparse_format, std::vector<D>>> cases
            = {{fmt_csr, all},
               {fmt_csc, all},
               {fmt_coo, {D::nan, D::inf, D::out_of_range, D::unsorted}},
               {fmt_ell, {D::nan, D::inf, D::out_of_range}},
               {fmt_bsr, {D::nan, D::inf, D::out_of_range, D::offsets}}};
        for(const auto& [f, defects] : cases)
            for(D defect : defects)
            {
                SCOPED_TRACE(format_name(f)
                             + " defect=" + std::to_string(static_cast<int>(defect)));
                auto h = build<T, I>(f, defect_base, 3, dir_r, dense);
                apply_defect(h, defect);
                EXPECT_EQ((check_matrix<T, I>(handle, h)),
                          s_defect_status[static_cast<int>(defect)]);
            }
    }

    TEST_F(ConvSpmat, CheckSpmatFormatsAndDefects)
    {
        check_formats<float, int32_t>(handle, base0);
        check_formats<rocsparse_double_complex, int64_t>(handle, base1);
        check_formats<rocsparse_float_complex, int32_t>(handle, base1);
    }

    // Fill mode of a triangular / symmetric matrix. The full dense matrix has entries on
    // both sides of the diagonal, so it is invalid for either fill mode. A matrix that
    // only holds the lower (upper) triangle is valid for the lower (upper) fill mode and
    // invalid for the opposite one.
    TEST_F(ConvSpmat, CheckSpmatFillMode)
    {
        const auto full = make_dense<double>();
        // Keeps the entries on and below (lower) or on and above (upper) the diagonal.
        const auto triangle = [&](rocsparse_fill_mode fill) {
            auto t = full;
            for(int64_t i = 0; i < M; ++i)
                for(int64_t j = 0; j < N; ++j)
                    if(fill == rocsparse_fill_mode_lower ? j > i : j < i)
                        t[i * N + j] = 0.0;
            return t;
        };
        const auto lower = triangle(rocsparse_fill_mode_lower),
                   upper = triangle(rocsparse_fill_mode_upper);
        ASSERT_NE(lower, full);
        ASSERT_NE(upper, full);
        ASSERT_NE(lower, upper);

        for(rocsparse_format f : {fmt_csr, fmt_csc, fmt_coo})
            for(auto type : {rocsparse_matrix_type_symmetric, rocsparse_matrix_type_triangular})
                for(auto fill : {rocsparse_fill_mode_lower, rocsparse_fill_mode_upper})
                {
                    SCOPED_TRACE(format_name(f) + " type=" + std::to_string(type)
                                 + " fill=" + std::to_string(fill));
                    const auto status_of = [&](const std::vector<double>& dense) {
                        return check_matrix<double, int32_t>(
                            handle,
                            build<double, int32_t>(f, base0, 3, dir_r, dense),
                            {type, fill});
                    };
                    EXPECT_EQ(status_of(full), rocsparse_data_status_invalid_fill);

                    const auto s_lower = status_of(lower), s_upper = status_of(upper);
                    const bool want_lower = fill == rocsparse_fill_mode_lower;
                    EXPECT_EQ(want_lower ? s_lower : s_upper, rocsparse_data_status_success);
                    EXPECT_EQ(want_lower ? s_upper : s_lower, rocsparse_data_status_invalid_fill);
                }
    }

    // 3 x 3 lower (L) and upper (U) triangular matrices in CSC format, checked as symmetric
    // and as triangular matrices with either fill mode. A matrix is valid only for the fill
    // mode of the triangle it stores.
    TEST_F(ConvSpmat, CheckMatrixCscFillMode)
    {
        const I                   m = 3, nnz = 6;
        const std::vector<I>      l_ptr = {0, 3, 5, 6}, u_ptr = {0, 1, 3, 6};
        const std::vector<I>      l_ind = {0, 1, 2, 1, 2, 2}, u_ind = {0, 0, 1, 0, 1, 2};
        const std::vector<double> l_val = {1, 2, 4, 3, 5, 6}, u_val = {1, 2, 3, 4, 5, 6};
        for(auto type : {rocsparse_matrix_type_symmetric, rocsparse_matrix_type_triangular})
            for(auto fill : {rocsparse_fill_mode_lower, rocsparse_fill_mode_upper})
                for(bool lower : {true, false})
                {
                    SCOPED_TRACE("type=" + std::to_string(type) + " fill=" + std::to_string(fill)
                                 + (lower ? " L" : " U"));
                    const auto     want = lower == (fill == rocsparse_fill_mode_lower)
                                              ? rocsparse_data_status_success
                                              : rocsparse_data_status_invalid_fill;
                    DevBuf<I>      d_ptr(lower ? l_ptr : u_ptr), d_ind(lower ? l_ind : u_ind);
                    DevBuf<double> d_val(lower ? l_val : u_val);
                    const auto     sorted = rocsparse_storage_mode_sorted;
                    size_t         size   = 0;
                    ASSERT_EQ(rocsparse_dcheck_matrix_csc_buffer_size(handle,
                                                                      m,
                                                                      m,
                                                                      nnz,
                                                                      d_val,
                                                                      d_ptr,
                                                                      d_ind,
                                                                      base0,
                                                                      type,
                                                                      fill,
                                                                      sorted,
                                                                      &size),
                              st_ok);
                    DevBuf<char> temp(size);
                    auto         ds = bad_ds;
                    ASSERT_EQ(rocsparse_dcheck_matrix_csc(handle,
                                                          m,
                                                          m,
                                                          nnz,
                                                          d_val,
                                                          d_ptr,
                                                          d_ind,
                                                          base0,
                                                          type,
                                                          fill,
                                                          sorted,
                                                          &ds,
                                                          temp),
                              st_ok);
                    EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
                    EXPECT_EQ(ds, want);
                }
    }

    // check_matrix_gebsc

    // The block patterns of the matrices above in BSC format, with 1 x 1 and 2 x 2 blocks,
    // both block directions and both storage modes.
    TEST_F(ConvSpmat, CheckMatrixGebscFillMode)
    {
        const auto dirs     = {rocsparse_direction_row, rocsparse_direction_column};
        const auto storages = {rocsparse_storage_mode_sorted, rocsparse_storage_mode_unsorted};
        const I    mb = 3, nnzb = 6;
        const std::vector<I> l_ptr = {0, 3, 5, 6}, u_ptr = {0, 1, 3, 6};
        const std::vector<I> l_ind = {0, 1, 2, 1, 2, 2}, u_ind = {0, 0, 1, 0, 1, 2};
        for(I bd : {1, 2})
            for(auto dir : dirs)
                for(auto storage : storages)
                    for(auto type :
                        {rocsparse_matrix_type_symmetric, rocsparse_matrix_type_triangular})
                        for(auto fill : {rocsparse_fill_mode_lower, rocsparse_fill_mode_upper})
                            for(bool lower : {true, false})
                            {
                                SCOPED_TRACE("block_dim=" + std::to_string(bd)
                                             + " dir=" + std::to_string(dir)
                                             + " storage=" + std::to_string(storage)
                                             + " type=" + std::to_string(type) + " fill="
                                             + std::to_string(fill) + (lower ? " L" : " U"));
                                const auto want = lower == (fill == rocsparse_fill_mode_lower)
                                                      ? rocsparse_data_status_success
                                                      : rocsparse_data_status_invalid_fill;
                                std::vector<double> val(nnzb * bd * bd);
                                for(size_t k = 0; k < val.size(); ++k)
                                    val[k] = double(k + 1);
                                DevBuf<I> d_ptr(lower ? l_ptr : u_ptr),
                                    d_ind(lower ? l_ind : u_ind);
                                DevBuf<double> d_val(val);
                                size_t         size = 0;
                                ASSERT_EQ(rocsparse_dcheck_matrix_gebsc_buffer_size(handle,
                                                                                    dir,
                                                                                    mb,
                                                                                    mb,
                                                                                    nnzb,
                                                                                    bd,
                                                                                    bd,
                                                                                    d_val,
                                                                                    d_ptr,
                                                                                    d_ind,
                                                                                    base0,
                                                                                    type,
                                                                                    fill,
                                                                                    storage,
                                                                                    &size),
                                          st_ok);
                                DevBuf<char> temp(size);
                                auto         ds = bad_ds;
                                ASSERT_EQ(rocsparse_dcheck_matrix_gebsc(handle,
                                                                        dir,
                                                                        mb,
                                                                        mb,
                                                                        nnzb,
                                                                        bd,
                                                                        bd,
                                                                        d_val,
                                                                        d_ptr,
                                                                        d_ind,
                                                                        base0,
                                                                        type,
                                                                        fill,
                                                                        storage,
                                                                        &ds,
                                                                        temp),
                                          st_ok);
                                EXPECT_EQ(hipDeviceSynchronize(), hipSuccess);
                                EXPECT_EQ(ds, want);
                            }
    }

    // Row / column pointers in 64 bit with 32 bit indices are supported, the opposite is
    // not documented; and a matrix that declares unsorted storage may hold unsorted
    // indices.
    TEST_F(ConvSpmat, CheckSpmatIndexTypesAndStorage)
    {
        const auto dense = make_dense<float>();
        for(rocsparse_format f : {fmt_csr, fmt_csc, fmt_bsr})
        {
            SCOPED_TRACE(format_name(f));
            const auto      h64 = build<float, int64_t>(f, base0, 3, dir_r, dense);
            const auto      h32 = build<float, int32_t>(f, base0, 3, dir_r, dense);
            DevBuf<int64_t> d_ptr64(h64.ptr), d_ind64(h64.ind);
            DevBuf<int32_t> d_ptr32(h32.ptr), d_ind32(h32.ind);
            DevBuf<float>   d_val(h32.val);

            const auto create =
                [&](Spmat& out, void* p, void* i, rocsparse_indextype pt, rocsparse_indextype it) {
                    const auto R = h32.rows, C = h32.cols, Z = h32.nnz;
                    const auto B = h32.base;
                    void*      V = d_val.get();
                    if(f == fmt_csr)
                        return rocsparse_create_csr_descr(&out, R, C, Z, p, i, V, pt, it, B, f32);
                    if(f == fmt_csc)
                        return rocsparse_create_csc_descr(&out, R, C, Z, p, i, V, pt, it, B, f32);
                    return rocsparse_create_bsr_descr(
                        &out, R, C, Z, h32.dir, h32.bd, p, i, V, pt, it, B, f32);
                };
            // (64 bit pointers, 32 bit indices) and (64, 64) are supported; (32, 64) is
            // not documented as supported or unsupported.
            const std::
                array<std::tuple<void*, void*, rocsparse_indextype, rocsparse_indextype, bool>, 3>
                    combos = {{{d_ptr64.get(), d_ind32.get(), i64, i32, true},
                               {d_ptr32.get(), d_ind64.get(), i32, i64, false},
                               {d_ptr64.get(), d_ind64.get(), i64, i64, true}}};
            for(const auto& [p, i, pt, it, required] : combos)
            {
                Spmat descr;
                ASSERT_EQ(create(descr, p, i, pt, it), st_ok);
                auto       ds = bad_ds;
                const auto st = run_check(handle, descr, {}, &ds);
                if(required)
                    EXPECT_EQ(st, st_ok);
                else
                    EXPECT_STATUS_IN(st, st_ok, rocsparse_status_not_implemented);
                if(st == st_ok)
                    EXPECT_EQ(ds, rocsparse_data_status_success);
            }

            if(f != fmt_bsr)
            {
                auto h = h32;
                apply_defect(h, Defect::unsorted);
                Attributes unsorted;
                unsorted.storage = rocsparse_storage_mode_unsorted;
                EXPECT_EQ((check_matrix<float, int32_t>(handle, h, unsorted)),
                          rocsparse_data_status_success);
            }
        }
    }

    // Formats and value types the routine does not support, and invalid arguments.
    TEST_F(ConvSpmat, CheckSpmatUnsupportedAndArguments)
    {
        const auto csr = build<float, int32_t>(fmt_csr, base0, 3, dir_r, make_dense<float>());
        DevMat<float, int32_t> d_csr(csr);
        Spmat                  descr;
        ASSERT_EQ(create_descr(csr, d_csr, descr), st_ok);
        const auto ok_or_ni = [&](Spmat& other) {
            auto ds = rocsparse_data_status_success;
            EXPECT_STATUS_IN(
                run_check(handle, other, {}, &ds), st_ok, rocsparse_status_not_implemented);
        };

        // Value types that are not supported.
        for(auto type : {rocsparse_datatype_i8_r,
                         rocsparse_datatype_u8_r,
                         rocsparse_datatype_i32_r,
                         rocsparse_datatype_u32_r})
        {
            Spmat other;
            ASSERT_EQ(rocsparse_create_csr_descr(&other,
                                                 csr.rows,
                                                 csr.cols,
                                                 csr.nnz,
                                                 d_csr.ptr,
                                                 d_csr.ind,
                                                 d_csr.val,
                                                 i32,
                                                 i32,
                                                 csr.base,
                                                 type),
                      st_ok);
            ok_or_ni(other);
        }
        // Coordinate (AoS) and blocked ELL matrices are not supported.
        const auto aos = build<float, int32_t>(fmt_aos, base0, 3, dir_r, make_dense<float>());
        DevMat<float, int32_t> d_aos(aos);
        DevBuf<int32_t>        ind(M * N);
        DevBuf<float>          val(M * N);
        Spmat                  aos_descr, bell;
        ASSERT_EQ(create_descr(aos, d_aos, aos_descr), st_ok);
        ASSERT_EQ(rocsparse_create_bell_descr(&bell, M, N, dir_r, 2, 2, ind, val, i32, base0, f32),
                  st_ok);
        ok_or_ni(aos_descr);
        ok_or_ni(bell);

        // Invalid arguments.
        auto       ds   = rocsparse_data_status_success;
        size_t     size = 0;
        const auto chk
            = [&](rocsparse_handle            h,
                  rocsparse_const_spmat_descr d,
                  rocsparse_data_status*      s,
                  rocsparse_check_spmat_stage stage,
                  size_t* sz) { return rocsparse_check_spmat(h, d, s, stage, sz, nullptr); };
        EXPECT_EQ(chk(nullptr, descr, &ds, chk_size, &size), rocsparse_status_invalid_handle);
        EXPECT_EQ(chk(handle, nullptr, &ds, chk_size, &size), st_ptr);
        EXPECT_EQ(chk(handle, descr, nullptr, chk_size, &size), st_ptr);
        EXPECT_EQ(chk(handle, descr, &ds, static_cast<rocsparse_check_spmat_stage>(99), &size),
                  st_val);
        EXPECT_EQ(chk(handle, descr, &ds, chk_cmp, nullptr), st_ptr);

        // Batched matrices are not supported; the header does not say which status is
        // returned.
        Spmat batched;
        ASSERT_EQ(create_descr(csr, d_csr, batched), st_ok);
        ASSERT_EQ(rocsparse_csr_set_strided_batch(batched, 2, csr.rows + 1, csr.nnz), st_ok);
        EXPECT_REJECTED(chk(handle, batched, &ds, chk_size, &size));
    }
} // namespace
