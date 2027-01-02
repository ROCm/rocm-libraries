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

// COO, ELL and HYB matrix checkers: duplicate coordinates, row ordering, an
// ELL failure that the HYB checker must not replace with the COO result, and
// the row batches of the unsorted ELL duplicate pass.
#include "unit_test_utils.hpp"

#include "../../library/src/util/check_matrix_ell_unsorted.hpp"
#include "rocsparse_hyb_mat.hpp"
#include "unit_test_device_conv_common.hpp"
#include "unit_test_grid_clamp.hpp"

#include <algorithm>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

using namespace rocsparse_ut;

namespace
{
    constexpr auto k_ok   = rocsparse_data_status_success;
    constexpr auto k_dup  = rocsparse_data_status_duplicate_entry;
    constexpr auto k_sort = rocsparse_data_status_invalid_sorting;
    constexpr auto k_fill = rocsparse_data_status_invalid_fill;
    constexpr auto k_idx  = rocsparse_data_status_invalid_index;
    constexpr auto k_nan  = rocsparse_data_status_nan;

    template <typename T>
    T nan_of()
    {
        return scalar<T>(std::numeric_limits<float>::quiet_NaN());
    }

    int base_of(rocsparse_index_base base)
    {
        return base == rocsparse_index_base_one ? 1 : 0;
    }

    // Every check in this file gets a temporary buffer of exactly the queried size,
    // followed by k_canary bytes that the check must leave unchanged.
    constexpr size_t        k_canary      = 4096;
    constexpr unsigned char k_canary_byte = 0xA5;

    struct guarded_buffer
    {
        size_t              bytes;
        device_vector<char> mem;

        explicit guarded_buffer(size_t size)
            : bytes(size)
            , mem(size + k_canary)
        {
            EXPECT_EQ(hipMemset(mem.ptr, k_canary_byte, bytes + k_canary), hipSuccess);
        }

        void* ptr() const
        {
            return mem.ptr;
        }

        void expect_canary() const
        {
            const std::vector<char> tail  = to_host(mem.ptr + bytes, k_canary);
            const auto              moved = std::count_if(tail.begin(), tail.end(), [](char c) {
                return static_cast<unsigned char>(c) != k_canary_byte;
            });
            EXPECT_EQ(moved, 0) << "bytes written past the queried buffer size " << bytes;
        }
    };

    using convut::HybMat;
    using convut::MatDescr;
    using convut::pick;
    using convut::Spmat;

    void set_spmat(rocsparse_spmat_descr  descr,
                   rocsparse_matrix_type  type,
                   rocsparse_fill_mode    uplo,
                   rocsparse_storage_mode storage)
    {
        ASSERT_EQ(
            rocsparse_spmat_set_attribute(descr, rocsparse_spmat_matrix_type, &type, sizeof(type)),
            rocsparse_status_success);
        ASSERT_EQ(
            rocsparse_spmat_set_attribute(descr, rocsparse_spmat_fill_mode, &uplo, sizeof(uplo)),
            rocsparse_status_success);
        ASSERT_EQ(rocsparse_spmat_set_attribute(
                      descr, rocsparse_spmat_storage_mode, &storage, sizeof(storage)),
                  rocsparse_status_success);
    }

    rocsparse_data_status run_spmat(rocsparse_handle       handle,
                                    rocsparse_spmat_descr  descr,
                                    rocsparse_matrix_type  type,
                                    rocsparse_fill_mode    uplo,
                                    rocsparse_storage_mode storage)
    {
        set_spmat(descr, type, uplo, storage);
        rocsparse_data_status data  = k_fill;
        size_t                bytes = 0;
        const auto            query = rocsparse_check_spmat(
            handle, descr, &data, rocsparse_check_spmat_stage_buffer_size, &bytes, nullptr);
        EXPECT_EQ(query, rocsparse_status_success);
        if(query != rocsparse_status_success)
            return k_fill;
        guarded_buffer work(bytes);
        data = k_fill;
        // The compute stage does not use buffer_size.
        const auto check
            = rocsparse_check_spmat(handle,
                                    descr,
                                    &data,
                                    rocsparse_check_spmat_stage_compute,
                                    storage == rocsparse_storage_mode_unsorted ? nullptr : &bytes,
                                    work.ptr());
        EXPECT_EQ(check, rocsparse_status_success);
        work.expect_canary();
        if(check != rocsparse_status_success)
            return k_fill;
        return data;
    }

    template <typename T>
    void expect_coo_public(rocsparse_handle                  handle,
                           rocsparse_int                     m,
                           rocsparse_int                     n,
                           const std::vector<rocsparse_int>& rows,
                           const std::vector<rocsparse_int>& cols,
                           rocsparse_index_base              base,
                           rocsparse_matrix_type             type,
                           rocsparse_fill_mode               uplo,
                           rocsparse_storage_mode            storage,
                           rocsparse_data_status             expected)
    {
        const rocsparse_int          nnz = static_cast<rocsparse_int>(rows.size());
        device_vector<rocsparse_int> row(rows);
        device_vector<rocsparse_int> col(cols);
        device_vector<T>             val(std::vector<T>(rows.size(), scalar<T>(1)));
        size_t                       bytes = 0;
        ASSERT_EQ(pick<T>(rocsparse_scheck_matrix_coo_buffer_size,
                          rocsparse_dcheck_matrix_coo_buffer_size,
                          rocsparse_ccheck_matrix_coo_buffer_size,
                          rocsparse_zcheck_matrix_coo_buffer_size)(
                      handle, m, n, nnz, val, row, col, base, type, uplo, storage, &bytes),
                  rocsparse_status_success);
        guarded_buffer        work(bytes);
        rocsparse_data_status data = k_fill;
        ASSERT_EQ(
            pick<T>(rocsparse_scheck_matrix_coo,
                    rocsparse_dcheck_matrix_coo,
                    rocsparse_ccheck_matrix_coo,
                    rocsparse_zcheck_matrix_coo)(
                handle, m, n, nnz, val, row, col, base, type, uplo, storage, &data, work.ptr()),
            rocsparse_status_success);
        EXPECT_EQ(data, expected);
        work.expect_canary();
        EXPECT_EQ(to_host(row), rows);
        EXPECT_EQ(to_host(col), cols);
    }

    template <typename T, typename I>
    void expect_coo_spmat(rocsparse_handle       handle,
                          int64_t                m,
                          int64_t                n,
                          const std::vector<I>&  rows,
                          const std::vector<I>&  cols,
                          rocsparse_index_base   base,
                          rocsparse_matrix_type  type,
                          rocsparse_fill_mode    uplo,
                          rocsparse_storage_mode storage,
                          rocsparse_data_status  expected)
    {
        const bool       empty = rows.empty();
        std::vector<T>   vals(rows.size(), scalar<T>(1));
        device_vector<I> drow(rows);
        device_vector<I> dcol(cols);
        device_vector<T> dval(vals);
        Spmat            descr;
        ASSERT_EQ(rocsparse_create_coo_descr(&descr,
                                             m,
                                             n,
                                             static_cast<int64_t>(rows.size()),
                                             empty ? nullptr : drow.ptr,
                                             empty ? nullptr : dcol.ptr,
                                             empty ? nullptr : dval.ptr,
                                             it_of<I>(),
                                             base,
                                             dt_of<T>()),
                  rocsparse_status_success);
        EXPECT_EQ(run_spmat(handle, descr, type, uplo, storage), expected);
        EXPECT_EQ(to_host(drow), rows);
        EXPECT_EQ(to_host(dcol), cols);
    }

    std::vector<rocsparse_int>
        shift_base(const std::vector<int>& zero_based, int base, bool allow_negative)
    {
        std::vector<rocsparse_int> out(zero_based.size());
        for(size_t i = 0; i < zero_based.size(); ++i)
        {
            const int v = zero_based[i];
            out[i]      = (v < 0 && allow_negative) ? static_cast<rocsparse_int>(v)
                                                    : static_cast<rocsparse_int>(v + base);
        }
        return out;
    }

    struct coo_case
    {
        const char*           name;
        std::vector<int>      rows;
        std::vector<int>      cols;
        rocsparse_data_status sorted;
        rocsparse_data_status unsorted;
    };

    // Sorted storage is ordered by row, then by column, with no repeated coordinate.
    // Unsorted storage has no order, so a duplicate pair can be separated by entries
    // in the same row or in the same column.
    const std::vector<coo_case>& general_coo_cases()
    {
        static const std::vector<coo_case> cases = {
            {"valid", {0, 0, 1}, {0, 1, 1}, k_ok, k_ok},
            {"duplicate", {0, 0, 1}, {0, 0, 1}, k_dup, k_dup},
            {"duplicate_last", {0, 1, 1}, {0, 1, 1}, k_dup, k_dup},
            {"descending_row", {1, 0, 0}, {1, 0, 1}, k_sort, k_ok},
            {"descending_col", {0, 0, 1}, {1, 0, 1}, k_sort, k_ok},
            {"duplicate_unsorted", {0, 1, 0}, {0, 1, 0}, k_sort, k_dup},
            {"duplicate_row_separated", {0, 0, 0}, {0, 1, 0}, k_sort, k_dup},
            {"duplicate_col_separated", {0, 1, 0}, {0, 0, 0}, k_sort, k_dup},
            {"invalid_index", {-1, 0, 1}, {0, 1, 1}, k_idx, k_idx},
        };
        return cases;
    }

    std::vector<coo_case> triangle_coo_cases(rocsparse_fill_mode uplo)
    {
        if(uplo == rocsparse_fill_mode_lower)
        {
            return {{"valid", {0, 1, 1}, {0, 0, 1}, k_ok, k_ok},
                    {"duplicate", {1, 1, 1}, {0, 0, 1}, k_dup, k_dup},
                    {"duplicate_last", {0, 1, 1}, {0, 0, 0}, k_dup, k_dup},
                    {"descending_row", {1, 0}, {0, 0}, k_sort, k_ok},
                    {"descending_col", {1, 1}, {1, 0}, k_sort, k_ok},
                    {"duplicate_separated", {1, 0, 1}, {0, 0, 0}, k_sort, k_dup},
                    {"duplicate_row_separated", {1, 1, 1}, {0, 1, 0}, k_sort, k_dup},
                    {"wrong_triangle", {0}, {1}, k_fill, k_fill}};
        }
        return {{"valid", {0, 0, 1}, {0, 1, 1}, k_ok, k_ok},
                {"duplicate", {0, 0, 1}, {1, 1, 1}, k_dup, k_dup},
                {"duplicate_last", {0, 0, 0}, {0, 1, 1}, k_dup, k_dup},
                {"descending_row", {1, 0}, {1, 1}, k_sort, k_ok},
                {"descending_col", {0, 0}, {1, 0}, k_sort, k_ok},
                {"duplicate_separated", {0, 1, 0}, {1, 1, 1}, k_sort, k_dup},
                {"duplicate_row_separated", {0, 0, 0}, {0, 1, 0}, k_sort, k_dup},
                {"wrong_triangle", {1}, {0}, k_fill, k_fill}};
    }

    template <typename T>
    void run_coo_matrix(rocsparse_handle handle, const char* type_name, bool with_spmat_i64)
    {
        const rocsparse_matrix_type types[] = {rocsparse_matrix_type_general,
                                               rocsparse_matrix_type_symmetric,
                                               rocsparse_matrix_type_hermitian,
                                               rocsparse_matrix_type_triangular};
        const rocsparse_fill_mode  uplos[] = {rocsparse_fill_mode_lower, rocsparse_fill_mode_upper};
        const rocsparse_index_base bases[] = {rocsparse_index_base_zero, rocsparse_index_base_one};
        const rocsparse_storage_mode storages[]
            = {rocsparse_storage_mode_sorted, rocsparse_storage_mode_unsorted};

        for(auto type : types)
            for(auto uplo : uplos)
                for(auto base : bases)
                    for(auto storage : storages)
                    {
                        const int                   b       = base_of(base);
                        const bool                  general = type == rocsparse_matrix_type_general;
                        const std::vector<coo_case> cases
                            = general ? std::vector<coo_case>(general_coo_cases())
                                      : triangle_coo_cases(uplo);
                        for(const auto& item : cases)
                        {
                            SCOPED_TRACE(std::string(type_name) + " " + item.name + " type "
                                         + std::to_string(type) + " uplo " + std::to_string(uplo)
                                         + " base " + std::to_string(b) + " storage "
                                         + std::to_string(storage));
                            const auto rows     = shift_base(item.rows, b, true);
                            const auto cols     = shift_base(item.cols, b, true);
                            const auto expected = storage == rocsparse_storage_mode_sorted
                                                      ? item.sorted
                                                      : item.unsorted;
                            expect_coo_public<T>(
                                handle, 2, 2, rows, cols, base, type, uplo, storage, expected);
                            if(with_spmat_i64)
                            {
                                std::vector<int64_t> r64(rows.begin(), rows.end());
                                std::vector<int64_t> c64(cols.begin(), cols.end());
                                expect_coo_spmat<T, int64_t>(
                                    handle, 2, 2, r64, c64, base, type, uplo, storage, expected);
                            }
                            else
                            {
                                std::vector<int32_t> r32(rows.begin(), rows.end());
                                std::vector<int32_t> c32(cols.begin(), cols.end());
                                expect_coo_spmat<T, int32_t>(
                                    handle, 2, 2, r32, c32, base, type, uplo, storage, expected);
                            }
                        }
                    }
    }

    template <typename T>
    void expect_ell_public(rocsparse_handle                  handle,
                           rocsparse_int                     m,
                           rocsparse_int                     n,
                           rocsparse_int                     width,
                           const std::vector<rocsparse_int>& cols,
                           const std::vector<T>&             vals,
                           rocsparse_index_base              base,
                           rocsparse_storage_mode            storage,
                           rocsparse_data_status             expected)
    {
        device_vector<rocsparse_int> dcol(cols);
        device_vector<T>             dval(vals);
        size_t                       bytes = 0;
        ASSERT_EQ(pick<T>(rocsparse_scheck_matrix_ell_buffer_size,
                          rocsparse_dcheck_matrix_ell_buffer_size,
                          rocsparse_ccheck_matrix_ell_buffer_size,
                          rocsparse_zcheck_matrix_ell_buffer_size)(handle,
                                                                   m,
                                                                   n,
                                                                   width,
                                                                   dval,
                                                                   dcol,
                                                                   base,
                                                                   rocsparse_matrix_type_general,
                                                                   rocsparse_fill_mode_lower,
                                                                   storage,
                                                                   &bytes),
                  rocsparse_status_success);
        guarded_buffer        work(bytes);
        rocsparse_data_status data = k_fill;
        ASSERT_EQ(pick<T>(rocsparse_scheck_matrix_ell,
                          rocsparse_dcheck_matrix_ell,
                          rocsparse_ccheck_matrix_ell,
                          rocsparse_zcheck_matrix_ell)(handle,
                                                       m,
                                                       n,
                                                       width,
                                                       dval,
                                                       dcol,
                                                       base,
                                                       rocsparse_matrix_type_general,
                                                       rocsparse_fill_mode_lower,
                                                       storage,
                                                       &data,
                                                       work.ptr()),
                  rocsparse_status_success);
        EXPECT_EQ(data, expected);
        work.expect_canary();
        EXPECT_EQ(to_host(dcol), cols);
    }

    // Column-major ELL. `rows[row]` lists that row's columns in slot order.
    // A negative entry is padding and stays -1 for both index bases.
    template <typename I>
    void ell_pack(const std::vector<std::vector<int>>& rows,
                  int                                  width,
                  int                                  base,
                  std::vector<I>&                      cols)
    {
        const int64_t m = static_cast<int64_t>(rows.size());
        cols.assign(static_cast<size_t>(m * width), static_cast<I>(-1));
        for(int64_t row = 0; row < m; ++row)
            for(int j = 0; j < static_cast<int>(rows[row].size()) && j < width; ++j)
            {
                const int c = rows[row][j];
                cols[static_cast<size_t>(m * j + row)]
                    = c < 0 ? static_cast<I>(-1) : static_cast<I>(c + base);
            }
    }

    // `cols` holds the m * width column indices in column-major order.
    template <typename T, typename I>
    void expect_ell_spmat(rocsparse_handle       handle,
                          int64_t                m,
                          int64_t                n,
                          int64_t                width,
                          const std::vector<I>&  cols,
                          rocsparse_index_base   base,
                          rocsparse_storage_mode storage,
                          rocsparse_data_status  expected)
    {
        const bool       empty = cols.empty();
        std::vector<T>   vals(cols.size(), scalar<T>(1));
        device_vector<I> dcol(cols);
        device_vector<T> dval(vals);
        Spmat            descr;
        ASSERT_EQ(rocsparse_create_ell_descr(&descr,
                                             m,
                                             n,
                                             empty ? nullptr : dcol.ptr,
                                             empty ? nullptr : dval.ptr,
                                             width,
                                             it_of<I>(),
                                             base,
                                             dt_of<T>()),
                  rocsparse_status_success);
        EXPECT_EQ(
            run_spmat(
                handle, descr, rocsparse_matrix_type_general, rocsparse_fill_mode_lower, storage),
            expected);
        EXPECT_EQ(to_host(dcol), cols);
    }

    template <typename T, typename I>
    void expect_ell(rocsparse_handle                     handle,
                    const char*                          type_name,
                    const char*                          name,
                    int                                  m,
                    int                                  n,
                    int                                  width,
                    const std::vector<std::vector<int>>& rows,
                    rocsparse_index_base                 base,
                    rocsparse_storage_mode               storage,
                    rocsparse_data_status                expected,
                    bool                                 spmat)
    {
        SCOPED_TRACE(std::string(type_name) + " " + name + " base " + std::to_string(base_of(base))
                     + " storage " + std::to_string(storage) + (spmat ? " spmat" : " api"));
        std::vector<I> cols;
        ell_pack<I>(rows, width, base_of(base), cols);
        if(spmat)
        {
            expect_ell_spmat<T, I>(handle, m, n, width, cols, base, storage, expected);
            return;
        }
        std::vector<rocsparse_int> cols32(cols.begin(), cols.end());
        std::vector<T>             vals(cols.size(), scalar<T>(1));
        expect_ell_public<T>(handle, m, n, width, cols32, vals, base, storage, expected);
    }

    template <typename T>
    void run_ell(rocsparse_handle handle, const char* type_name, bool i64)
    {
        const rocsparse_index_base bases[] = {rocsparse_index_base_zero, rocsparse_index_base_one};
        const rocsparse_storage_mode storages[]
            = {rocsparse_storage_mode_sorted, rocsparse_storage_mode_unsorted};
        struct ell_case
        {
            const char*                   name;
            int                           n;
            int                           width;
            std::vector<std::vector<int>> rows;
            rocsparse_data_status         sorted;
            rocsparse_data_status         unsorted;
        };
        // A repeated column is a duplicate entry in both storage modes; in unsorted
        // storage the pair need not be adjacent. Every slot from the first -1 of a row
        // onward is padding, whatever it holds.
        const std::vector<ell_case> cases = {
            {"valid", 2, 2, {{0, 1}, {0, 1}}, k_ok, k_ok},
            {"duplicate_adjacent", 2, 2, {{0, 0}, {0, 1}}, k_dup, k_dup},
            {"duplicate_separated", 4, 3, {{0, 1, 0}, {1, 2, 3}}, k_sort, k_dup},
            {"decreasing_unique", 4, 3, {{2, 0, 1}, {3, 1, 0}}, k_sort, k_ok},
            {"padded", 4, 3, {{0}, {1}}, k_ok, k_ok},
            {"repeat_after_padding", 4, 3, {{2, -1, 2}, {1, -1, -1}}, k_ok, k_ok},
            {"repeats_after_padding", 5, 5, {{0, 1, -1, 1, 1}, {3}}, k_ok, k_ok},
            {"duplicate_before_padding", 4, 3, {{1, 1, -1}, {0}}, k_dup, k_dup},
            {"separated_duplicate_before_padding", 5, 5, {{2, 1, 2, -1, 1}, {0}}, k_sort, k_dup},
            {"invalid_index", 2, 2, {{0, 5}, {0, 1}}, k_idx, k_idx},
        };
        for(const auto& item : cases)
            for(auto base : bases)
                for(auto storage : storages)
                {
                    const auto expected
                        = storage == rocsparse_storage_mode_sorted ? item.sorted : item.unsorted;
                    const int m = static_cast<int>(item.rows.size());
                    if(i64)
                        expect_ell<T, int64_t>(handle,
                                               type_name,
                                               item.name,
                                               m,
                                               item.n,
                                               item.width,
                                               item.rows,
                                               base,
                                               storage,
                                               expected,
                                               true);
                    else
                    {
                        expect_ell<T, int32_t>(handle,
                                               type_name,
                                               item.name,
                                               m,
                                               item.n,
                                               item.width,
                                               item.rows,
                                               base,
                                               storage,
                                               expected,
                                               false);
                        expect_ell<T, int32_t>(handle,
                                               type_name,
                                               item.name,
                                               m,
                                               item.n,
                                               item.width,
                                               item.rows,
                                               base,
                                               storage,
                                               expected,
                                               true);
                    }
                }
    }

    // An ELL slot `index` (column-major) of the converted HYB matrix is set to `col`.
    struct ell_poke
    {
        int64_t index;
        int     col;
    };

    template <typename T>
    void expect_hyb(rocsparse_handle             handle,
                    const char*                  type_name,
                    const char*                  name,
                    rocsparse_index_base         base,
                    rocsparse_storage_mode       storage,
                    rocsparse_int                n,
                    const std::vector<int>&      row_ptr,
                    const std::vector<int>&      col_ind,
                    const std::vector<T>&        vals,
                    rocsparse_int                ell_width,
                    rocsparse_hyb_partition      part,
                    rocsparse_data_status        expected,
                    const std::vector<ell_poke>& pokes = {})
    {
        SCOPED_TRACE(std::string(type_name) + " " + name + " base " + std::to_string(base_of(base))
                     + " storage " + std::to_string(storage));
        const int                  b = base_of(base);
        const rocsparse_int        m = static_cast<rocsparse_int>(row_ptr.size() - 1);
        std::vector<rocsparse_int> hrow(row_ptr.size());
        std::vector<rocsparse_int> hcol(col_ind.size());
        for(size_t i = 0; i < row_ptr.size(); ++i)
            hrow[i] = row_ptr[i] + b;
        for(size_t i = 0; i < col_ind.size(); ++i)
            hcol[i] = col_ind[i] + b;
        device_vector<rocsparse_int> drow(hrow);
        device_vector<rocsparse_int> dcol(hcol);
        device_vector<T>             dval(vals);
        MatDescr                     descr(base);
        HybMat                       hyb;
        ASSERT_NE(descr.get(), nullptr);
        ASSERT_EQ(rocsparse_create_hyb_mat(&hyb), rocsparse_status_success);
        ASSERT_NE(hyb.get(), nullptr);
        ASSERT_EQ(
            pick<T>(rocsparse_scsr2hyb, rocsparse_dcsr2hyb, rocsparse_ccsr2hyb, rocsparse_zcsr2hyb)(
                handle, m, n, descr, dval.ptr, drow.ptr, dcol.ptr, hyb, ell_width, part),
            rocsparse_status_success);
        for(const auto& poke : pokes)
        {
            ASSERT_LT(poke.index, static_cast<int64_t>(hyb.get()->m) * hyb.get()->ell_width);
            const rocsparse_int value
                = poke.col < 0 ? rocsparse_int(-1) : static_cast<rocsparse_int>(poke.col + b);
            UT_CHECK_HIP(hipMemcpy(
                hyb.get()->ell_col_ind + poke.index, &value, sizeof(value), hipMemcpyHostToDevice));
        }
        size_t bytes = 0;
        ASSERT_EQ(rocsparse_check_matrix_hyb_buffer_size(handle,
                                                         hyb,
                                                         base,
                                                         rocsparse_matrix_type_general,
                                                         rocsparse_fill_mode_lower,
                                                         storage,
                                                         &bytes),
                  rocsparse_status_success);
        guarded_buffer        work(bytes);
        rocsparse_data_status data = k_fill;
        ASSERT_EQ(rocsparse_check_matrix_hyb(handle,
                                             hyb,
                                             base,
                                             rocsparse_matrix_type_general,
                                             rocsparse_fill_mode_lower,
                                             storage,
                                             &data,
                                             work.ptr()),
                  rocsparse_status_success);
        EXPECT_EQ(data, expected);
        work.expect_canary();
    }

    template <typename T>
    void run_hyb(rocsparse_handle handle, const char* type_name)
    {
        const T                    one     = scalar<T>(1);
        const T                    nan     = nan_of<T>();
        const auto                 user    = rocsparse_hyb_partition_user;
        const rocsparse_index_base bases[] = {rocsparse_index_base_zero, rocsparse_index_base_one};
        const rocsparse_storage_mode storages[]
            = {rocsparse_storage_mode_sorted, rocsparse_storage_mode_unsorted};
        for(auto base : bases)
            for(auto storage : storages)
            {
                const bool sorted   = storage == rocsparse_storage_mode_sorted;
                const auto separate = sorted ? k_sort : k_dup;
                // clang-format off
                expect_hyb<T>(handle, type_name, "finite_ell_only", base, storage, 2,
                              {0, 1, 2}, {0, 1}, {one, one},
                              0, rocsparse_hyb_partition_max, k_ok);
                expect_hyb<T>(handle, type_name, "nan_ell_only", base, storage, 2,
                              {0, 1, 2}, {0, 1}, {nan, one},
                              0, rocsparse_hyb_partition_max, k_nan);
                expect_hyb<T>(handle, type_name, "finite_coo_tail", base, storage, 2,
                              {0, 2, 3}, {0, 1, 1}, {one, one, one},
                              1, user, k_ok);
                expect_hyb<T>(handle, type_name, "nan_ell_valid_coo", base, storage, 2,
                              {0, 2, 3}, {0, 1, 1}, {nan, one, one},
                              1, user, k_nan);
                expect_hyb<T>(handle, type_name, "valid_ell_nan_coo", base, storage, 2,
                              {0, 2, 3}, {0, 1, 1}, {one, nan, one},
                              1, user, k_nan);
                expect_hyb<T>(handle, type_name, "nan_ell_bad_coo", base, storage, 2,
                              {0, 2, 3}, {0, 5, 1}, {nan, one, one},
                              1, user, k_nan);
                // An ELL failure is reported without checking the COO part.
                expect_hyb<T>(handle, type_name, "bad_ell_nan_coo", base, storage, 2,
                              {0, 2, 3}, {0, 1, 1}, {one, nan, one},
                              1, user, k_idx, {{0, 5}});
                expect_hyb<T>(handle, type_name, "nan_ell_separated_duplicate_coo_tail", base,
                              storage, 4,
                              {0, 4, 5}, {0, 1, 2, 1, 1}, {nan, one, one, one, one},
                              1, user, k_nan);
                expect_hyb<T>(handle, type_name, "bad_ell_separated_duplicate_coo_tail", base,
                              storage, 4,
                              {0, 4, 5}, {0, 1, 2, 1, 1}, {one, one, one, one, one},
                              1, user, k_idx, {{1, 9}});
                expect_hyb<T>(handle, type_name, "duplicate_ell", base, storage, 2,
                              {0, 2, 3}, {0, 0, 1}, {one, one, one},
                              2, user, k_dup);

                // Every ELL slot from the first -1 of a row onward is padding.
                expect_hyb<T>(handle, type_name, "ell_repeat_after_padding", base, storage, 4,
                              {0, 1, 4}, {2, 0, 1, 3}, {one, one, one, one},
                              3, user, k_ok, {{4, 2}});
                expect_hyb<T>(handle, type_name, "ell_duplicate_before_padding", base, storage, 4,
                              {0, 2, 3}, {1, 1, 0}, {one, one, one},
                              3, user, k_dup);

                // Rows 0 and 1 keep their first entry in the ELL part, the rest is the COO part.
                expect_hyb<T>(handle, type_name, "valid_coo_tail", base, storage, 4,
                              {0, 3, 5}, {0, 1, 2, 0, 3}, {one, one, one, one, one},
                              1, user, k_ok);
                expect_hyb<T>(handle, type_name, "duplicate_coo_tail", base, storage, 4,
                              {0, 3, 4}, {0, 1, 1, 1}, {one, one, one, one},
                              1, user, k_dup);
                expect_hyb<T>(handle, type_name, "separated_duplicate_coo_tail", base, storage, 4,
                              {0, 4, 5}, {0, 1, 2, 1, 1}, {one, one, one, one, one},
                              1, user, separate);

                // The ELL and COO parts are checked separately, so a coordinate stored
                // once in each part is not reported.
                expect_hyb<T>(handle, type_name, "ell_coo_cross_duplicate", base, storage, 4,
                              {0, 2, 3}, {0, 0, 1}, {one, one, one},
                              1, user, k_ok);
                // clang-format on
            }
    }

    struct coo_coords
    {
        std::vector<int64_t> rows;
        std::vector<int64_t> cols;
    };

    constexpr int64_t k_scale_dim = 1000;
    constexpr int64_t k_scale_nnz = 100000;

    // Distinct coordinates of a k_scale_dim x k_scale_dim matrix, 100 per row, ordered by
    // row, then by column. Every column index is a multiple of 10.
    coo_coords scale_coo_sorted()
    {
        coo_coords c;
        c.rows.resize(k_scale_nnz);
        c.cols.resize(k_scale_nnz);
        for(int64_t k = 0; k < k_scale_nnz; ++k)
        {
            c.rows[k] = k / 100;
            c.cols[k] = (k % 100) * 10;
        }
        return c;
    }

    coo_coords shuffled(const coo_coords& in)
    {
        std::vector<size_t> perm(in.rows.size());
        std::iota(perm.begin(), perm.end(), size_t{0});
        std::mt19937 gen(1094);
        std::shuffle(perm.begin(), perm.end(), gen);
        coo_coords out = in;
        for(size_t k = 0; k < perm.size(); ++k)
        {
            out.rows[k] = in.rows[perm[k]];
            out.cols[k] = in.cols[perm[k]];
        }
        return out;
    }

    coo_coords with_copy(coo_coords c, int64_t from, int64_t to)
    {
        c.rows[to] = c.rows[from];
        c.cols[to] = c.cols[from];
        return c;
    }

    template <typename I>
    std::vector<I> as_index(const std::vector<int64_t>& zero_based, int base)
    {
        std::vector<I> out(zero_based.size());
        for(size_t k = 0; k < zero_based.size(); ++k)
            out[k] = static_cast<I>(zero_based[k] + base);
        return out;
    }

    // The public 32-bit API and rocsparse_check_spmat with 32-bit and 64-bit indices.
    void expect_coo_scale(rocsparse_handle       handle,
                          const char*            name,
                          const coo_coords&      c,
                          rocsparse_index_base   base,
                          rocsparse_storage_mode storage,
                          rocsparse_data_status  expected)
    {
        SCOPED_TRACE(std::string("coo scale ") + name + " base " + std::to_string(base_of(base))
                     + " storage " + std::to_string(storage));
        const int  b       = base_of(base);
        const auto general = rocsparse_matrix_type_general;
        const auto lower   = rocsparse_fill_mode_lower;
        expect_coo_public<float>(handle,
                                 k_scale_dim,
                                 k_scale_dim,
                                 as_index<rocsparse_int>(c.rows, b),
                                 as_index<rocsparse_int>(c.cols, b),
                                 base,
                                 general,
                                 lower,
                                 storage,
                                 expected);
        expect_coo_spmat<float, int32_t>(handle,
                                         k_scale_dim,
                                         k_scale_dim,
                                         as_index<int32_t>(c.rows, b),
                                         as_index<int32_t>(c.cols, b),
                                         base,
                                         general,
                                         lower,
                                         storage,
                                         expected);
        expect_coo_spmat<float, int64_t>(handle,
                                         k_scale_dim,
                                         k_scale_dim,
                                         as_index<int64_t>(c.rows, b),
                                         as_index<int64_t>(c.cols, b),
                                         base,
                                         general,
                                         lower,
                                         storage,
                                         expected);
    }

    constexpr int k_ell_scale_m     = 1000;
    constexpr int k_ell_scale_n     = 64;
    constexpr int k_ell_scale_width = 8;

    // Distinct columns in every row, in an order that is not increasing.
    std::vector<std::vector<int>> scale_ell_unsorted()
    {
        std::vector<std::vector<int>> rows(k_ell_scale_m, std::vector<int>(k_ell_scale_width));
        for(int r = 0; r < k_ell_scale_m; ++r)
            for(int j = 0; j < k_ell_scale_width; ++j)
                rows[r][j] = (r * 7 + j * 11) % k_ell_scale_n;
        return rows;
    }

    std::vector<std::vector<int>> scale_ell_sorted()
    {
        auto rows = scale_ell_unsorted();
        for(auto& row : rows)
            std::sort(row.begin(), row.end());
        return rows;
    }

    void expect_ell_scale(rocsparse_handle                     handle,
                          const char*                          name,
                          const std::vector<std::vector<int>>& rows,
                          rocsparse_index_base                 base,
                          rocsparse_storage_mode               storage,
                          rocsparse_data_status                expected)
    {
        for(bool spmat : {false, true})
            expect_ell<float, int32_t>(handle,
                                       "s",
                                       name,
                                       k_ell_scale_m,
                                       k_ell_scale_n,
                                       k_ell_scale_width,
                                       rows,
                                       base,
                                       storage,
                                       expected,
                                       spmat);
        expect_ell<float, int64_t>(handle,
                                   "s64",
                                   name,
                                   k_ell_scale_m,
                                   k_ell_scale_n,
                                   k_ell_scale_width,
                                   rows,
                                   base,
                                   storage,
                                   expected,
                                   true);
    }

    // CSR rows of 8 to 12 increasing columns; with an ELL width of 8 the remainder of a
    // row goes to the COO part.
    void scale_hyb_csr(bool duplicate, std::vector<int>& row_ptr, std::vector<int>& col_ind)
    {
        row_ptr.assign(1, 0);
        col_ind.clear();
        for(int r = 0; r < k_ell_scale_m; ++r)
        {
            const int count = 8 + r % 5;
            for(int j = 0; j < count; ++j)
                col_ind.push_back(j * 5);
            row_ptr.push_back(static_cast<int>(col_ind.size()));
        }
        if(duplicate)
        {
            // Row 504 has 12 entries; its last two are in the COO part.
            const int end    = row_ptr[505];
            col_ind[end - 1] = col_ind[end - 2];
        }
    }

    void expect_hyb_scale(rocsparse_handle       handle,
                          const char*            name,
                          bool                   duplicate,
                          rocsparse_index_base   base,
                          rocsparse_storage_mode storage,
                          rocsparse_data_status  expected)
    {
        std::vector<int> row_ptr;
        std::vector<int> col_ind;
        scale_hyb_csr(duplicate, row_ptr, col_ind);
        const std::vector<float> vals(col_ind.size(), 1.0f);
        expect_hyb<float>(handle,
                          "s",
                          name,
                          base,
                          storage,
                          k_ell_scale_n,
                          row_ptr,
                          col_ind,
                          vals,
                          k_ell_scale_width,
                          rocsparse_hyb_partition_user,
                          expected);
    }

    // The duplicate pass of the unsorted ELL check on its own, sorting batches within
    // limits. Returns the status it reports.
    template <typename I>
    rocsparse_status run_ell_duplicate_pass(rocsparse_handle                               handle,
                                            I                                              n,
                                            I                                              width,
                                            const std::vector<std::vector<int>>&           rows,
                                            rocsparse_index_base                           base,
                                            const rocsparse::check_matrix_ell_sort_limits& limits,
                                            rocsparse_data_status&                         data)
    {
        const I        m = static_cast<I>(rows.size());
        std::vector<I> cols;
        ell_pack<I>(rows, static_cast<int>(width), base_of(base), cols);
        device_vector<I> dcol(cols);

        rocsparse::check_matrix_ell_workspace ws;
        const rocsparse_status query = rocsparse::check_matrix_ell_workspace_query<I>(
            handle, m, n, width, rocsparse_storage_mode_unsorted, ws, limits);
        if(query != rocsparse_status_success)
            return query;

        guarded_buffer work(ws.total);
        EXPECT_EQ(hipMemset(work.ptr(), 0, sizeof(rocsparse_data_status)), hipSuccess);
        data                         = k_fill;
        const rocsparse_status check = rocsparse::check_matrix_ell_unsorted_duplicates<I>(
            handle, m, n, width, dcol.ptr, base, &data, work.ptr(), limits);
        work.expect_canary();
        return check;
    }

    // Rows of 4 distinct columns that are not in increasing order. Each full row ends with
    // the column that the next row starts with, so a sort segment that crosses the boundary
    // between two full rows holds a repeated column. Row 5 ends with padding.
    std::vector<std::vector<int>> batch_ell_rows()
    {
        std::vector<std::vector<int>> rows;
        for(int r = 0; r < 7; ++r)
            rows.push_back({r, r + 2, r + 3, r + 1});
        rows[5][3] = -1;
        return rows;
    }

    template <typename I>
    void expect_ell_batches(rocsparse_handle handle, const char* type_name)
    {
        const I    n     = 16;
        const I    width = 4;
        const auto valid = batch_ell_rows();
        const int  m     = static_cast<int>(valid.size());

        // name, rows, expected
        std::vector<std::tuple<std::string, std::vector<std::vector<int>>, rocsparse_data_status>>
            cases;
        cases.emplace_back("valid", valid, k_ok);
        for(int r = 0; r < m; ++r)
        {
            auto rows  = valid;
            rows[r][2] = rows[r][0];
            cases.emplace_back("duplicate_row_" + std::to_string(r), rows, k_dup);
        }
        // With 2 rows per batch, rows 3 and 4 are on either side of a batch boundary.
        auto both  = valid;
        both[3][2] = both[3][0];
        both[4][2] = both[4][0];
        cases.emplace_back("duplicate_rows_3_4", both, k_dup);

        // Batches of 1, 2, 3 and 6 rows set by the entry limit, with and without unused
        // entries below it, one batch of all rows, and the library default; then batches of
        // 1, 2, 3 and 6 rows set by the row limit, alone and below a larger entry limit.
        const int64_t entries = rocsparse::check_matrix_ell_sort_limits{}.entries;
        const rocsparse::check_matrix_ell_sort_limits limits[] = {{4},
                                                                  {5},
                                                                  {8},
                                                                  {11},
                                                                  {12},
                                                                  {24},
                                                                  {27},
                                                                  {28},
                                                                  {},
                                                                  {entries, 1},
                                                                  {entries, 2},
                                                                  {entries, 3},
                                                                  {entries, 6},
                                                                  {12, 2},
                                                                  {27, 3}};

        for(auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
            for(const auto& item : cases)
                for(const auto& limit : limits)
                {
                    SCOPED_TRACE(std::string(type_name) + " " + std::get<0>(item) + " base "
                                 + std::to_string(base_of(base)) + " entries "
                                 + std::to_string(limit.entries) + " rows "
                                 + std::to_string(limit.rows));
                    rocsparse_data_status data = k_fill;
                    EXPECT_EQ(run_ell_duplicate_pass<I>(
                                  handle, n, width, std::get<1>(item), base, limit, data),
                              rocsparse_status_success);
                    EXPECT_EQ(data, std::get<2>(item));
                }

        // A limit below the ELL width cannot hold one row.
        const rocsparse::check_matrix_ell_sort_limits narrow{width - 1};
        rocsparse_data_status                         data = k_fill;
        EXPECT_FALSE(rocsparse::check_matrix_ell_sort_supported(
            rocsparse_storage_mode_unsorted, width, narrow));
        EXPECT_TRUE(rocsparse::check_matrix_ell_sort_supported(
            rocsparse_storage_mode_sorted, width, narrow));
        EXPECT_EQ(run_ell_duplicate_pass<I>(
                      handle, n, width, valid, rocsparse_index_base_zero, narrow, data),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(
            rocsparse::check_matrix_ell_unsorted_duplicates<I>(
                handle, I(m), n, width, nullptr, rocsparse_index_base_zero, &data, nullptr, narrow),
            rocsparse_status_not_implemented);
    }

    // The unsorted COO duplicate pass sorts keys of as many bits as max(m, n) - 1 + idx_base
    // needs, so a wide or a tall matrix has keys above the bits of its short side.
    void expect_coo_shape(rocsparse_handle            handle,
                          const char*                 name,
                          int64_t                     m,
                          int64_t                     n,
                          const std::vector<int64_t>& rows,
                          const std::vector<int64_t>& cols,
                          rocsparse_data_status       sorted,
                          rocsparse_data_status       unsorted)
    {
        const auto general = rocsparse_matrix_type_general;
        const auto lower   = rocsparse_fill_mode_lower;
        for(auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
            for(auto storage : {rocsparse_storage_mode_sorted, rocsparse_storage_mode_unsorted})
            {
                SCOPED_TRACE(std::string("coo shape ") + name + " base "
                             + std::to_string(base_of(base)) + " storage "
                             + std::to_string(storage));
                const int  b        = base_of(base);
                const auto expected = storage == rocsparse_storage_mode_sorted ? sorted : unsorted;
                expect_coo_public<float>(handle,
                                         static_cast<rocsparse_int>(m),
                                         static_cast<rocsparse_int>(n),
                                         as_index<rocsparse_int>(rows, b),
                                         as_index<rocsparse_int>(cols, b),
                                         base,
                                         general,
                                         lower,
                                         storage,
                                         expected);
                expect_coo_spmat<float, int32_t>(handle,
                                                 m,
                                                 n,
                                                 as_index<int32_t>(rows, b),
                                                 as_index<int32_t>(cols, b),
                                                 base,
                                                 general,
                                                 lower,
                                                 storage,
                                                 expected);
                expect_coo_spmat<float, int64_t>(handle,
                                                 m,
                                                 n,
                                                 as_index<int64_t>(rows, b),
                                                 as_index<int64_t>(cols, b),
                                                 base,
                                                 general,
                                                 lower,
                                                 storage,
                                                 expected);
            }
    }

    // The public 32-bit API and rocsparse_check_spmat with 32-bit and 64-bit indices.
    void expect_ell_shape(rocsparse_handle                     handle,
                          const char*                          name,
                          int                                  n,
                          int                                  width,
                          const std::vector<std::vector<int>>& rows,
                          rocsparse_data_status                sorted,
                          rocsparse_data_status                unsorted)
    {
        const int m = static_cast<int>(rows.size());
        for(auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
            for(auto storage : {rocsparse_storage_mode_sorted, rocsparse_storage_mode_unsorted})
            {
                const auto expected = storage == rocsparse_storage_mode_sorted ? sorted : unsorted;
                for(bool spmat : {false, true})
                    expect_ell<float, int32_t>(
                        handle, "s", name, m, n, width, rows, base, storage, expected, spmat);
                expect_ell<float, int64_t>(
                    handle, "s64", name, m, n, width, rows, base, storage, expected, true);
            }
    }

    // A one-row ELL matrix with 64-bit indices through rocsparse_check_spmat, for columns that
    // do not fit int. A negative entry is padding and stays -1 for both index bases.
    void expect_ell_row_index64(rocsparse_handle            handle,
                                const char*                 name,
                                int64_t                     n,
                                const std::vector<int64_t>& row,
                                rocsparse_index_base        base,
                                rocsparse_storage_mode      storage,
                                rocsparse_data_status       expected)
    {
        SCOPED_TRACE(std::string("ell i64 ") + name + " base " + std::to_string(base_of(base))
                     + " storage " + std::to_string(storage));
        std::vector<int64_t> cols(row.size());
        for(size_t j = 0; j < row.size(); ++j)
            cols[j] = row[j] < 0 ? int64_t(-1) : row[j] + base_of(base);
        expect_ell_spmat<float, int64_t>(
            handle, 1, n, static_cast<int64_t>(cols.size()), cols, base, storage, expected);
    }

    template <typename T>
    void run_shapes(rocsparse_handle handle, const char* type_name)
    {
        const rocsparse_index_base bases[] = {rocsparse_index_base_zero, rocsparse_index_base_one};
        const rocsparse_storage_mode storages[]
            = {rocsparse_storage_mode_sorted, rocsparse_storage_mode_unsorted};
        const rocsparse_matrix_type types[] = {rocsparse_matrix_type_general,
                                               rocsparse_matrix_type_triangular,
                                               rocsparse_matrix_type_symmetric,
                                               rocsparse_matrix_type_hermitian};
        for(auto base : bases)
            for(auto storage : storages)
                for(auto type : types)
                    for(auto uplo : {rocsparse_fill_mode_lower, rocsparse_fill_mode_upper})
                    {
                        SCOPED_TRACE(std::string(type_name) + " empty type "
                                     + std::to_string(type));
                        expect_coo_public<T>(handle, 0, 0, {}, {}, base, type, uplo, storage, k_ok);
                        expect_coo_public<T>(handle, 2, 2, {}, {}, base, type, uplo, storage, k_ok);
                        const int b = base_of(base);
                        expect_coo_public<T>(handle,
                                             1,
                                             1,
                                             {static_cast<rocsparse_int>(b)},
                                             {static_cast<rocsparse_int>(b)},
                                             base,
                                             type,
                                             uplo,
                                             storage,
                                             k_ok);
                    }
        for(auto base : bases)
            for(auto storage : storages)
            {
                SCOPED_TRACE(std::string(type_name) + " ell empty");
                expect_ell_public<T>(handle, 0, 0, 0, {}, {}, base, storage, k_ok);
                expect_ell_public<T>(handle, 2, 2, 0, {}, {}, base, storage, k_ok);
                const int                  b   = base_of(base);
                std::vector<rocsparse_int> col = {static_cast<rocsparse_int>(b)};
                std::vector<T>             val = {scalar<T>(1)};
                expect_ell_public<T>(handle, 1, 1, 1, col, val, base, storage, k_ok);
            }
    }
}

class CheckMatrixDefects : public HandleTest
{
};

TEST_F(CheckMatrixDefects, CooFloat)
{
    run_coo_matrix<float>(handle, "s", false);
}
TEST_F(CheckMatrixDefects, CooDouble)
{
    run_coo_matrix<double>(handle, "d", false);
}
TEST_F(CheckMatrixDefects, CooComplexFloat)
{
    run_coo_matrix<rocsparse_float_complex>(handle, "c", false);
}
TEST_F(CheckMatrixDefects, CooComplexDouble)
{
    run_coo_matrix<rocsparse_double_complex>(handle, "z", false);
}
TEST_F(CheckMatrixDefects, CooFloatIndex64)
{
    run_coo_matrix<float>(handle, "s64", true);
}
TEST_F(CheckMatrixDefects, CooComplexDoubleIndex64)
{
    run_coo_matrix<rocsparse_double_complex>(handle, "z64", true);
}

TEST_F(CheckMatrixDefects, EllFloat)
{
    run_ell<float>(handle, "s", false);
}
TEST_F(CheckMatrixDefects, EllDouble)
{
    run_ell<double>(handle, "d", false);
}
TEST_F(CheckMatrixDefects, EllComplexFloat)
{
    run_ell<rocsparse_float_complex>(handle, "c", false);
}
TEST_F(CheckMatrixDefects, EllComplexDouble)
{
    run_ell<rocsparse_double_complex>(handle, "z", false);
}
TEST_F(CheckMatrixDefects, EllFloatIndex64)
{
    run_ell<float>(handle, "s64", true);
}
TEST_F(CheckMatrixDefects, EllComplexDoubleIndex64)
{
    run_ell<rocsparse_double_complex>(handle, "z64", true);
}

TEST_F(CheckMatrixDefects, EllRejectsNonGeneral)
{
    device_vector<rocsparse_int> col(std::vector<rocsparse_int>{0});
    device_vector<float>         val(std::vector<float>{1.0f});
    size_t                       bytes = 0;
    EXPECT_EQ(rocsparse_scheck_matrix_ell_buffer_size(handle,
                                                      1,
                                                      1,
                                                      1,
                                                      val.ptr,
                                                      col.ptr,
                                                      rocsparse_index_base_zero,
                                                      rocsparse_matrix_type_triangular,
                                                      rocsparse_fill_mode_lower,
                                                      rocsparse_storage_mode_sorted,
                                                      &bytes),
              rocsparse_status_invalid_value);
    EXPECT_EQ(rocsparse_scheck_matrix_ell_buffer_size(handle,
                                                      1,
                                                      1,
                                                      1,
                                                      val.ptr,
                                                      col.ptr,
                                                      rocsparse_index_base_zero,
                                                      rocsparse_matrix_type_general,
                                                      rocsparse_fill_mode_upper,
                                                      rocsparse_storage_mode_unsorted,
                                                      &bytes),
              rocsparse_status_success);
}

// In unsorted storage the duplicate pass runs only when the first pass found no issue, so a
// matrix with an invalid index and a duplicate pair reports the invalid index. Sorted
// storage finds both in one pass and can report either. The ELL matrix is 2 x 3 because
// an ELL descriptor cannot be wider than n.
TEST_F(CheckMatrixDefects, UnsortedFirstPassIssueWins)
{
    const auto general = rocsparse_matrix_type_general;
    const auto lower   = rocsparse_fill_mode_lower;
    const auto u_mode  = rocsparse_storage_mode_unsorted;
    for(auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
    {
        SCOPED_TRACE("base " + std::to_string(base_of(base)));
        const auto                 rows = shift_base({5, 0, 0}, base_of(base), false);
        const auto                 cols = shift_base({0, 0, 0}, base_of(base), false);
        const std::vector<int32_t> r32(rows.begin(), rows.end());
        const std::vector<int32_t> c32(cols.begin(), cols.end());
        const std::vector<int64_t> r64(rows.begin(), rows.end());
        const std::vector<int64_t> c64(cols.begin(), cols.end());
        expect_coo_public<float>(handle, 2, 2, rows, cols, base, general, lower, u_mode, k_idx);
        expect_coo_spmat<float, int32_t>(
            handle, 2, 2, r32, c32, base, general, lower, u_mode, k_idx);
        expect_coo_spmat<float, int64_t>(
            handle, 2, 2, r64, c64, base, general, lower, u_mode, k_idx);

        const std::vector<std::vector<int>> ell_rows = {{5, 0, 0}, {1}};
        for(bool spmat : {false, true})
            expect_ell<float, int32_t>(
                handle, "s", "index_and_duplicate", 2, 3, 3, ell_rows, base, u_mode, k_idx, spmat);
        expect_ell<float, int64_t>(
            handle, "s64", "index_and_duplicate", 2, 3, 3, ell_rows, base, u_mode, k_idx, true);
    }
}

TEST_F(CheckMatrixDefects, HybFloat)
{
    run_hyb<float>(handle, "s");
}
TEST_F(CheckMatrixDefects, HybDouble)
{
    run_hyb<double>(handle, "d");
}
TEST_F(CheckMatrixDefects, HybComplexFloat)
{
    run_hyb<rocsparse_float_complex>(handle, "c");
}
TEST_F(CheckMatrixDefects, HybComplexDouble)
{
    run_hyb<rocsparse_double_complex>(handle, "z");
}

TEST_F(CheckMatrixDefects, EmptyAndSingle)
{
    run_shapes<float>(handle, "s");
    run_shapes<double>(handle, "d");
    run_shapes<rocsparse_float_complex>(handle, "c");
    run_shapes<rocsparse_double_complex>(handle, "z");
}

// The kernels run more than one block of 256 threads, so pairs are planted at the
// first and last entries and across the boundary between entries 255 and 256 of the
// sorted input. The unsorted duplicate pass scans a sorted copy, so the same pairs cover
// those threads in unsorted storage too; the shuffled input adds a pair whose entries
// are far apart in storage.
TEST_F(CheckMatrixDefects, CooScale)
{
    const coo_coords sorted   = scale_coo_sorted();
    const coo_coords unsorted = shuffled(sorted);
    const int64_t    last     = k_scale_nnz - 1;

    coo_coords descending = sorted;
    descending.rows[256]  = descending.rows[255] - 1;
    descending.cols[256]  = 5;

    const auto s_mode = rocsparse_storage_mode_sorted;
    const auto u_mode = rocsparse_storage_mode_unsorted;
    for(auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
    {
        for(auto storage : {s_mode, u_mode})
        {
            expect_coo_scale(handle, "valid", sorted, base, storage, k_ok);
            expect_coo_scale(handle, "dup_first", with_copy(sorted, 0, 1), base, storage, k_dup);
            expect_coo_scale(
                handle, "dup_last", with_copy(sorted, last - 1, last), base, storage, k_dup);
            expect_coo_scale(
                handle, "dup_boundary", with_copy(sorted, 255, 256), base, storage, k_dup);
        }
        expect_coo_scale(handle, "descending_row", descending, base, s_mode, k_sort);
        expect_coo_scale(handle, "descending_row", descending, base, u_mode, k_ok);

        expect_coo_scale(handle, "shuffled", unsorted, base, s_mode, k_sort);
        expect_coo_scale(handle, "shuffled", unsorted, base, u_mode, k_ok);
        expect_coo_scale(
            handle, "shuffled_dup_far_apart", with_copy(unsorted, 0, last), base, u_mode, k_dup);
    }
}

// The unsorted COO duplicate kernel clamps its grid like the CSR checker and grid-strides
// over the rest. With maxGridSize[0] at 1, 3 or 7, every sweep covers at most 7 * 256 of
// the 100000 entries, so pairs at the end of the sorted copy are only reached by a later
// sweep.
TEST_F(CheckMatrixDefects, CooUnsortedClampedGrid)
{
    const coo_coords sorted   = scale_coo_sorted();
    const coo_coords unsorted = shuffled(sorted);
    const int64_t    last     = k_scale_nnz - 1;
    const auto       u_mode   = rocsparse_storage_mode_unsorted;
    for(int limit : {1, 3, 7})
    {
        SCOPED_TRACE("maxGridSize[0] " + std::to_string(limit));
        ScopedMaxGridSizeX clamp(handle, limit);
        for(auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
        {
            expect_coo_scale(handle, "valid", unsorted, base, u_mode, k_ok);
            expect_coo_scale(
                handle, "dup_last", with_copy(sorted, last - 1, last), base, u_mode, k_dup);
            expect_coo_scale(
                handle, "dup_boundary", with_copy(sorted, 255, 256), base, u_mode, k_dup);
            expect_coo_scale(handle,
                             "shuffled_dup_far_apart",
                             with_copy(unsorted, 0, last),
                             base,
                             u_mode,
                             k_dup);
        }
    }
}

// The entry between the two entries of a pair, and the entries that differ only in bit 19,
// need more key bits than the short side of a 2 x 2^20 or 2^20 x 2 matrix.
TEST_F(CheckMatrixDefects, CooWideAndTall)
{
    const int64_t long_side = int64_t(1) << 20;
    const int64_t high      = int64_t(1) << 19;
    expect_coo_shape(
        handle, "wide_duplicate", 2, long_side, {0, 0, 0}, {0, high, 0}, k_sort, k_dup);
    expect_coo_shape(
        handle, "tall_duplicate", long_side, 2, {5, high, 5}, {1, 1, 1}, k_sort, k_dup);
    // The entry between the pair has the same low bits as the pair.
    expect_coo_shape(handle,
                     "tall_duplicate_low_bits",
                     long_side,
                     2,
                     {5, high + 5, 5},
                     {1, 1, 1},
                     k_sort,
                     k_dup);
    expect_coo_shape(handle, "wide_high_bit", 2, long_side, {0, 0}, {high + 1, 1}, k_sort, k_ok);
    expect_coo_shape(handle, "tall_high_bit", long_side, 2, {high + 5, 5}, {1, 1}, k_sort, k_ok);
}

// Columns of a row with 2^20 columns that differ only in bit 19 are distinct, and the last
// column sorts before the padding.
TEST_F(CheckMatrixDefects, EllHighBits)
{
    const int n    = 1 << 20;
    const int high = 1 << 19;
    expect_ell_shape(handle, "high_bit_increasing", n, 2, {{1, high + 1}, {0, high}}, k_ok, k_ok);
    expect_ell_shape(handle, "high_bit_unordered", n, 2, {{high + 1, 1}, {high, 0}}, k_sort, k_ok);
    expect_ell_shape(
        handle, "high_bit_duplicate", n, 3, {{high + 1, 1, high + 1}, {0}}, k_sort, k_dup);
    expect_ell_shape(handle, "last_column", n, 3, {{n - 1, 0, -1}, {0, n - 1}}, k_sort, k_ok);
}

// With 64-bit indices and 2^33 columns, the columns n - 1 and 2^32 - 1 differ only in bit 32,
// and the ELL padding, which the duplicate pass stores as n, has only bit 33 set. The pair
// of n - 1 is only adjacent after a sort on all of these bits, and padding sorted on the low
// 32 bits would end the scan of the row before the pair.
TEST_F(CheckMatrixDefects, UnsortedIndex64AboveBit31)
{
    const int64_t n       = int64_t(1) << 33;
    const int64_t low     = (int64_t(1) << 32) - 1;
    const auto    general = rocsparse_matrix_type_general;
    const auto    lower   = rocsparse_fill_mode_lower;
    for(auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
        for(auto storage : {rocsparse_storage_mode_sorted, rocsparse_storage_mode_unsorted})
        {
            SCOPED_TRACE("coo i64 base " + std::to_string(base_of(base)) + " storage "
                         + std::to_string(storage));
            const int  b        = base_of(base);
            const bool unsorted = storage == rocsparse_storage_mode_unsorted;
            expect_coo_spmat<float, int64_t>(handle,
                                             1,
                                             n,
                                             as_index<int64_t>({0, 0, 0}, b),
                                             as_index<int64_t>({n - 1, low, n - 1}, b),
                                             base,
                                             general,
                                             lower,
                                             storage,
                                             unsorted ? k_dup : k_sort);
            expect_coo_spmat<float, int64_t>(handle,
                                             1,
                                             n,
                                             as_index<int64_t>({0, 0}, b),
                                             as_index<int64_t>({n - 1, low}, b),
                                             base,
                                             general,
                                             lower,
                                             storage,
                                             unsorted ? k_ok : k_sort);
            expect_ell_row_index64(handle,
                                   "bit_32_duplicate",
                                   n,
                                   {n - 1, low, n - 1, -1},
                                   base,
                                   storage,
                                   unsorted ? k_dup : k_sort);
            expect_ell_row_index64(handle,
                                   "bit_32_unique",
                                   n,
                                   {n - 1, low, -1, -1},
                                   base,
                                   storage,
                                   unsorted ? k_ok : k_sort);
        }
}

// One thread checks one row, so pairs are planted in the first and last rows and in
// rows 255 and 256 on either side of the block boundary.
TEST_F(CheckMatrixDefects, EllScale)
{
    const auto s_mode = rocsparse_storage_mode_sorted;
    const auto u_mode = rocsparse_storage_mode_unsorted;
    const auto copy   = [](std::vector<std::vector<int>> rows, int row, int from, int to) {
        rows[row][to] = rows[row][from];
        return rows;
    };
    const auto sorted   = scale_ell_sorted();
    const auto unsorted = scale_ell_unsorted();
    const int  last_row = k_ell_scale_m - 1;
    const int  last     = k_ell_scale_width - 1;
    for(auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
    {
        for(auto storage : {s_mode, u_mode})
        {
            expect_ell_scale(handle, "valid", sorted, base, storage, k_ok);
            expect_ell_scale(handle, "dup_first_row", copy(sorted, 0, 0, 1), base, storage, k_dup);
            expect_ell_scale(handle,
                             "dup_last_row",
                             copy(sorted, last_row, last - 1, last),
                             base,
                             storage,
                             k_dup);
            expect_ell_scale(handle, "dup_row_255", copy(sorted, 255, 3, 4), base, storage, k_dup);
            expect_ell_scale(handle, "dup_row_256", copy(sorted, 256, 3, 4), base, storage, k_dup);
        }
        expect_ell_scale(handle, "unordered", unsorted, base, s_mode, k_sort);
        expect_ell_scale(handle, "unordered", unsorted, base, u_mode, k_ok);
        expect_ell_scale(
            handle, "unordered_dup_first_row", copy(unsorted, 0, 0, last), base, u_mode, k_dup);
        expect_ell_scale(
            handle, "unordered_dup_last_row", copy(unsorted, last_row, 0, 1), base, u_mode, k_dup);
        expect_ell_scale(
            handle, "unordered_dup_row_255", copy(unsorted, 255, 1, 6), base, u_mode, k_dup);
        expect_ell_scale(
            handle, "unordered_dup_row_256", copy(unsorted, 256, 1, 6), base, u_mode, k_dup);
    }
}

// The unsorted ELL duplicate pass sorts whole rows in batches that fit the 32-bit sizes and
// launch limits of the segmented sort. A lowered entry or row limit splits a small matrix
// into several batches, which must report the same status as a single batch.
TEST_F(CheckMatrixDefects, EllUnsortedBatches)
{
    expect_ell_batches<int32_t>(handle, "i32");
    expect_ell_batches<int64_t>(handle, "i64");
}

// A batch of the library default fits both the 32-bit sizes of the segmented sort and the
// 32-bit work-item count of its launches, which give a row at most one block of the sort
// configuration. With 2^29 rows, the entry limit alone allows more than 2^32 / block_size
// rows for the widths up to block_size.
TEST_F(CheckMatrixDefects, EllUnsortedBatchFitsSortLaunch)
{
    using sort_config = rocsparse::primitives::segmented_radix_sort_keys_config;
    const int64_t max_entries
        = int64_t(std::numeric_limits<uint32_t>::max()) - (int64_t(sort_config::tile_size) - 1);
    const int64_t max_rows
        = int64_t(std::numeric_limits<uint32_t>::max()) / sort_config::block_size;
    const int32_t m = int32_t(1) << 29;
    for(int32_t width : {2, 3, 8, 9, 64, 65, 256, 257, 4096})
    {
        SCOPED_TRACE("width " + std::to_string(width));
        rocsparse::check_matrix_ell_workspace ws;
        ASSERT_EQ(rocsparse::check_matrix_ell_workspace_query<int32_t>(
                      handle, m, 16, width, rocsparse_storage_mode_unsorted, ws),
                  rocsparse_status_success);
        EXPECT_GE(ws.batch_rows, 1);
        EXPECT_LE(ws.batch_rows, max_rows);
        EXPECT_LE(ws.batch_rows * width, max_entries);
    }
}

// The segmented sort steps through a row in tiles of 4096 keys with a 32-bit offset, so the
// last tile of every row of a batch must start below 2^32 - 4096. With 65535 rows of width
// 65537, a batch of 2^32 - 1 entries would hold all rows, and the last tile of the last row
// would start at 2^32 - 2. These queries only compute the workspace layout.
TEST_F(CheckMatrixDefects, EllUnsortedBatchTileLimit)
{
    const int64_t limit    = int64_t(std::numeric_limits<uint32_t>::max()) - 4095;
    const auto    unsorted = rocsparse_storage_mode_unsorted;
    EXPECT_EQ(rocsparse::check_matrix_ell_sort_tile, 4096);
    EXPECT_EQ(rocsparse::check_matrix_ell_sort_limits{}.entries, limit);

    rocsparse::check_matrix_ell_workspace ws;
    ASSERT_EQ(rocsparse::check_matrix_ell_workspace_query<int32_t>(
                  handle, 65535, 65537, 65537, unsorted, ws),
              rocsparse_status_success);
    EXPECT_EQ(ws.batch_rows, 65534);
    EXPECT_LE(ws.batch_rows * 65537, limit);

    // One row of exactly the limit is one batch, and one more entry is not supported.
    const rocsparse::check_matrix_ell_sort_limits defaults{};
    EXPECT_TRUE(rocsparse::check_matrix_ell_sort_supported(unsorted, limit, defaults));
    EXPECT_FALSE(rocsparse::check_matrix_ell_sort_supported(unsorted, limit + 1, defaults));
    ASSERT_EQ(rocsparse::check_matrix_ell_workspace_query<int64_t>(
                  handle, 1, limit + 1, limit, unsorted, ws),
              rocsparse_status_success);
    EXPECT_EQ(ws.batch_rows, 1);
    EXPECT_EQ(rocsparse::check_matrix_ell_workspace_query<int64_t>(
                  handle, 1, limit + 2, limit + 1, unsorted, ws),
              rocsparse_status_not_implemented);
}

// The duplicate pass sorts a double buffer of two workspace arrays, so the segmented sort
// needs no temporary keys, and the workspace reserves the size of a double-buffer query.
// A query without the double buffer includes an array of all the keys of a batch.
TEST_F(CheckMatrixDefects, EllUnsortedSortSizeUsesDoubleBuffer)
{
    const int32_t                         m     = int32_t(1) << 20;
    const int32_t                         width = 1024;
    rocsparse::check_matrix_ell_workspace ws;
    ASSERT_EQ(rocsparse::check_matrix_ell_workspace_query<int32_t>(
                  handle, m, width, width, rocsparse_storage_mode_unsorted, ws),
              rocsparse_status_success);
    ASSERT_EQ(ws.batch_rows, m);

    const size_t entries    = static_cast<size_t>(ws.batch_rows) * width;
    const size_t keys_bytes = entries * sizeof(int32_t);
    size_t       double_buf = 0;
    size_t       single_buf = 0;
    ASSERT_EQ((rocsparse::primitives::segmented_radix_sort_keys_buffer_size<int32_t, int64_t>(
                  handle, entries, ws.batch_rows, 0, ws.end_bit, &double_buf, true)),
              rocsparse_status_success);
    ASSERT_EQ((rocsparse::primitives::segmented_radix_sort_keys_buffer_size<int32_t, int64_t>(
                  handle, entries, ws.batch_rows, 0, ws.end_bit, &single_buf)),
              rocsparse_status_success);
    EXPECT_EQ(ws.rocprim_bytes, double_buf);
    EXPECT_LT(ws.rocprim_bytes, keys_bytes);
    EXPECT_GE(single_buf, keys_bytes);
}

// One row of 4097 columns is longer than one 4096-key tile of the segmented sort, and
// n = 8192 needs two 7-bit radix passes. The two zeros of the duplicate row are still apart
// after the first pass, so a scan of the first-pass keys instead of the sorted keys misses
// them.
TEST_F(CheckMatrixDefects, EllUnsortedLongRow)
{
    const int64_t n     = 8192;
    const int64_t width = 4097;
    for(auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
        for(auto storage : {rocsparse_storage_mode_sorted, rocsparse_storage_mode_unsorted})
        {
            SCOPED_TRACE("base " + std::to_string(base_of(base)) + " storage "
                         + std::to_string(storage));
            const bool           unsorted = storage == rocsparse_storage_mode_unsorted;
            std::vector<int64_t> row(width);
            std::iota(row.begin(), row.end(), int64_t(base_of(base)));
            expect_ell_spmat<float, int64_t>(handle, 1, n, width, row, base, storage, k_ok);
            expect_ell_spmat<float, int32_t>(handle,
                                             1,
                                             n,
                                             width,
                                             std::vector<int32_t>(row.begin(), row.end()),
                                             base,
                                             storage,
                                             k_ok);
            row.back() = base_of(base);
            expect_ell_spmat<float, int64_t>(
                handle, 1, n, width, row, base, storage, unsorted ? k_dup : k_sort);
            expect_ell_spmat<float, int32_t>(handle,
                                             1,
                                             n,
                                             width,
                                             std::vector<int32_t>(row.begin(), row.end()),
                                             base,
                                             storage,
                                             unsorted ? k_dup : k_sort);
        }
}

// The public stages for ELL widths around the 2^32 - 4096 entries of one unsorted batch, and
// for 32-bit indices, dimensions and widths that do not fit them. The buffer size stage reads
// no matrix data, so the arrays are two-element placeholders; only descriptors that both
// stages reject reach the compute stage.
TEST_F(CheckMatrixDefects, EllWidthLimitStages)
{
    // Each column array holds invalid entries (-2), so a compute that skips the size checks
    // stops at the first one.
    const int64_t          limit    = int64_t(std::numeric_limits<uint32_t>::max()) - 4095;
    const int64_t          two31    = int64_t(1) << 31;
    const int64_t          two32    = int64_t(1) << 32;
    const auto             sorted   = rocsparse_storage_mode_sorted;
    const auto             unsorted = rocsparse_storage_mode_unsorted;
    const auto             i32      = rocsparse_indextype_i32;
    const auto             i64      = rocsparse_indextype_i64;
    const size_t           sentinel = 12345;
    device_vector<int32_t> col32(std::vector<int32_t>{-2, -2});
    device_vector<int64_t> col64(std::vector<int64_t>{-2, -2});
    device_vector<float>   val(std::vector<float>{1.0f, 1.0f});
    // A rejected compute call must not write the buffer, so it has no bytes before the canary.
    guarded_buffer buffer(0);
    const auto     check = [&](rocsparse_indextype         itype,
                           int64_t                     m,
                           int64_t                     n,
                           int64_t                     width,
                           rocsparse_storage_mode      storage,
                           rocsparse_check_spmat_stage stage,
                           size_t*                     bytes) {
        void* col = itype == i32 ? static_cast<void*>(col32.ptr) : static_cast<void*>(col64.ptr);
        Spmat descr;
        const auto created = rocsparse_create_ell_descr(&descr,
                                                        m,
                                                        n,
                                                        col,
                                                        val.ptr,
                                                        width,
                                                        itype,
                                                        rocsparse_index_base_zero,
                                                        rocsparse_datatype_f32_r);
        EXPECT_EQ(created, rocsparse_status_success);
        if(created != rocsparse_status_success)
            return created;
        set_spmat(descr, rocsparse_matrix_type_general, rocsparse_fill_mode_lower, storage);
        rocsparse_data_status data = k_fill;
        if(stage == rocsparse_check_spmat_stage_buffer_size)
            return rocsparse_check_spmat(handle, descr, &data, stage, bytes, nullptr);
        return rocsparse_check_spmat(handle, descr, &data, stage, nullptr, buffer.ptr());
    };
    const auto query   = rocsparse_check_spmat_stage_buffer_size;
    const auto compute = rocsparse_check_spmat_stage_compute;

    // One row of exactly the limit is supported.
    size_t bytes = sentinel;
    EXPECT_EQ(check(i64, 1, limit + 1, limit, unsorted, query, &bytes), rocsparse_status_success);
    EXPECT_GT(bytes, size_t(limit) * sizeof(int64_t));

    struct rejected_case
    {
        rocsparse_indextype    itype;
        int64_t                m;
        int64_t                n;
        int64_t                width;
        rocsparse_storage_mode storage;
    };
    // Converted to 32 bits, 2^32 is 0, 2^32 + 1 is 1, 2^32 + 2 is 2 and 2^31 is negative.
    // A width of 2^32 would let a nonempty row pass unchecked, and a row of 2^32 + 2 columns
    // would be checked against 2 columns.
    std::vector<rejected_case> rejected
        = {{i64, 1, limit + 2, limit + 1, unsorted}, {i64, 1, two32 + 1, two32, unsorted}};
    for(auto storage : {sorted, unsorted})
    {
        rejected.push_back({i32, 1, two31 + 1, two31, storage});
        rejected.push_back({i32, 1, two32 + 1, two32, storage});
        rejected.push_back({i32, 0, two32 + 1, two32, storage});
        rejected.push_back({i32, 1, two32 + 2, 2, storage});
        rejected.push_back({i32, two32 + 1, 1, 1, storage});
    }
    for(const auto& item : rejected)
    {
        SCOPED_TRACE("index type " + std::to_string(item.itype) + " m " + std::to_string(item.m)
                     + " n " + std::to_string(item.n) + " width " + std::to_string(item.width)
                     + " storage " + std::to_string(item.storage));
        bytes = sentinel;
        ASSERT_EQ(check(item.itype, item.m, item.n, item.width, item.storage, query, &bytes),
                  rocsparse_status_not_implemented);
        EXPECT_EQ(bytes, sentinel);
        EXPECT_EQ(check(item.itype, item.m, item.n, item.width, item.storage, compute, nullptr),
                  rocsparse_status_not_implemented);
        buffer.expect_canary();
    }

    bytes = sentinel;
    EXPECT_EQ(check(i64, 1, two32 + 1, two32, sorted, query, &bytes), rocsparse_status_success);
    EXPECT_EQ(bytes, size_t(256));

    for(auto storage : {sorted, unsorted})
    {
        SCOPED_TRACE("zero rows, storage " + std::to_string(storage));
        bytes = sentinel;
        EXPECT_EQ(check(i64, 0, two32 + 1, two32, storage, query, &bytes),
                  rocsparse_status_success);
        EXPECT_EQ(bytes, size_t(0));
    }
}

// rocsparse_check_spmat takes the dimensions of every format, the BSR block dimension, and
// the number of stored entries of the compressed formats in the index types of the
// descriptor. With 32-bit indices, a COO matrix with 2^32 + 2 rows or columns would be
// checked as one with 2, so a valid index above 1 would be reported as invalid. Both stages
// reject such descriptors before reading any array, so the arrays are small placeholders.
TEST_F(CheckMatrixDefects, CheckSpmatSizesFitIndexType)
{
    const int64_t          two31   = int64_t(1) << 31;
    const int64_t          two32   = int64_t(1) << 32;
    const auto             i32     = rocsparse_indextype_i32;
    const auto             i64     = rocsparse_indextype_i64;
    const auto             query   = rocsparse_check_spmat_stage_buffer_size;
    const auto             compute = rocsparse_check_spmat_stage_compute;
    const auto             base    = rocsparse_index_base_zero;
    const auto             f32     = rocsparse_datatype_f32_r;
    device_vector<int32_t> ptr32(std::vector<int32_t>{0, 0, 0, 0});
    device_vector<int32_t> ind32(std::vector<int32_t>{-2, -2, -2, -2});
    device_vector<int64_t> ptr64(std::vector<int64_t>{0, 0, 0, 0});
    device_vector<float>   val(std::vector<float>{1.0f, 1.0f, 1.0f, 1.0f});

    struct rejected_case
    {
        const char*                             name;
        std::function<rocsparse_status(Spmat&)> create;
    };
    const rejected_case rejected[] = {
        {"coo rows",
         [&](Spmat& d) {
             return rocsparse_create_coo_descr(
                 &d, two32 + 2, 8, 2, ind32.ptr, ind32.ptr, val.ptr, i32, base, f32);
         }},
        {"coo cols",
         [&](Spmat& d) {
             return rocsparse_create_coo_descr(
                 &d, 8, two32 + 2, 2, ind32.ptr, ind32.ptr, val.ptr, i32, base, f32);
         }},
        {"csr cols",
         [&](Spmat& d) {
             return rocsparse_create_csr_descr(
                 &d, 2, two32 + 2, 2, ptr32.ptr, ind32.ptr, val.ptr, i32, i32, base, f32);
         }},
        {"csr i32 nnz",
         [&](Spmat& d) {
             return rocsparse_create_csr_descr(
                 &d, 3, two31 - 1, two32, ptr32.ptr, ind32.ptr, val.ptr, i32, i32, base, f32);
         }},
        {"csr i64 offsets i32 rows",
         [&](Spmat& d) {
             return rocsparse_create_csr_descr(
                 &d, two32 + 2, 2, 2, ptr64.ptr, ind32.ptr, val.ptr, i64, i32, base, f32);
         }},
        {"csc rows",
         [&](Spmat& d) {
             return rocsparse_create_csc_descr(
                 &d, two32 + 2, 2, 2, ptr32.ptr, ind32.ptr, val.ptr, i32, i32, base, f32);
         }},
        {"bsr block_dim",
         [&](Spmat& d) {
             return rocsparse_create_bsr_descr(&d,
                                               1,
                                               1,
                                               1,
                                               rocsparse_direction_row,
                                               two32 + 1,
                                               ptr32.ptr,
                                               ind32.ptr,
                                               val.ptr,
                                               i32,
                                               i32,
                                               base,
                                               f32);
         }},
    };

    for(const auto& item : rejected)
        for(auto storage : {rocsparse_storage_mode_sorted, rocsparse_storage_mode_unsorted})
        {
            SCOPED_TRACE(std::string(item.name) + " storage " + std::to_string(storage));
            Spmat descr;
            ASSERT_EQ(item.create(descr), rocsparse_status_success);
            set_spmat(descr, rocsparse_matrix_type_general, rocsparse_fill_mode_lower, storage);
            rocsparse_data_status data  = k_fill;
            size_t                bytes = 12345;
            ASSERT_EQ(rocsparse_check_spmat(handle, descr, &data, query, &bytes, nullptr),
                      rocsparse_status_not_implemented);
            EXPECT_EQ(bytes, size_t(12345));
            guarded_buffer work(0);
            EXPECT_EQ(rocsparse_check_spmat(handle, descr, &data, compute, nullptr, work.ptr()),
                      rocsparse_status_not_implemented);
            EXPECT_EQ(data, k_fill);
            work.expect_canary();
        }
}

// rocsparse_check_spmat selects the stage by `stage` only. The buffer size stage needs
// buffer_size, and an ELL compute call needs temp_buffer even for an empty matrix, while a
// COO matrix without entries needs no buffer. The buffer size stage ignores temp_buffer and
// the compute stage ignores buffer_size. None of these calls
// launches a kernel.
TEST_F(CheckMatrixDefects, CheckSpmatBuffersByStage)
{
    const auto compute = rocsparse_check_spmat_stage_compute;
    const auto query   = rocsparse_check_spmat_stage_buffer_size;

    device_vector<rocsparse_int> col(std::vector<rocsparse_int>{0});
    device_vector<float>         val(std::vector<float>{1.0f});
    guarded_buffer               buffer(0);
    for(int64_t m : {1, 0})
    {
        SCOPED_TRACE("ELL rows " + std::to_string(m));
        Spmat ell;
        ASSERT_EQ(rocsparse_create_ell_descr(&ell,
                                             m,
                                             1,
                                             m > 0 ? col.ptr : nullptr,
                                             m > 0 ? val.ptr : nullptr,
                                             1,
                                             rocsparse_indextype_i32,
                                             rocsparse_index_base_zero,
                                             rocsparse_datatype_f32_r),
                  rocsparse_status_success);
        rocsparse_data_status data  = k_fill;
        size_t                bytes = 0;
        EXPECT_EQ(rocsparse_check_spmat(handle, ell, &data, compute, &bytes, nullptr),
                  rocsparse_status_invalid_pointer);
        EXPECT_EQ(rocsparse_check_spmat(handle, ell, &data, query, nullptr, buffer.ptr()),
                  rocsparse_status_invalid_pointer);
        if(m == 0)
        {
            bytes = 12345;
            EXPECT_EQ(rocsparse_check_spmat(handle, ell, &data, query, &bytes, buffer.ptr()),
                      rocsparse_status_success);
            EXPECT_EQ(bytes, size_t(0));
            data = k_fill;
            EXPECT_EQ(rocsparse_check_spmat(handle, ell, &data, compute, nullptr, buffer.ptr()),
                      rocsparse_status_success);
            EXPECT_EQ(data, k_ok);
        }
        buffer.expect_canary();
    }

    Spmat coo;
    ASSERT_EQ(rocsparse_create_coo_descr(&coo,
                                         2,
                                         2,
                                         0,
                                         nullptr,
                                         nullptr,
                                         nullptr,
                                         rocsparse_indextype_i32,
                                         rocsparse_index_base_zero,
                                         rocsparse_datatype_f32_r),
              rocsparse_status_success);
    rocsparse_data_status data  = k_fill;
    size_t                bytes = 0;
    EXPECT_EQ(rocsparse_check_spmat(handle, coo, &data, compute, &bytes, nullptr),
              rocsparse_status_success);
    EXPECT_EQ(data, k_ok);
    EXPECT_EQ(rocsparse_check_spmat(handle, coo, &data, compute, nullptr, nullptr),
              rocsparse_status_invalid_pointer);
}

// A HYB matrix whose ELL and COO parts both span more than one block of 256 threads.
TEST_F(CheckMatrixDefects, HybScale)
{
    for(auto base : {rocsparse_index_base_zero, rocsparse_index_base_one})
        for(auto storage : {rocsparse_storage_mode_sorted, rocsparse_storage_mode_unsorted})
        {
            expect_hyb_scale(handle, "valid", false, base, storage, k_ok);
            expect_hyb_scale(handle, "dup_coo_tail", true, base, storage, k_dup);
        }
}
