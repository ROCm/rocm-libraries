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

// bsrsv analysis reuse and zero-pivot ownership, on the block bidiagonal
// system of unit_test_internal_level2_bsrsv_test_matrix.hpp: reuse borrowing a
// bsric0, bsrilu0 or bsrsm analysis, a force after such a borrow, analyses
// written into a separate bsrsv container, and analyses of different index
// widths sharing one zero pivot. bsrsv_analysis_template and bsrsv_solve_core
// run at (i32, i32), (i64, i32) and (i64, i64). The public entry points and
// the analyses they share run at rocsparse_int, which is int64_t with
// rocsparse_ILP64.

#include "unit_test_device_level2_common.hpp"
#include "unit_test_grid_clamp.hpp"
#include "unit_test_internal_level2_bsrsv_test_matrix.hpp"

#include "rocsparse_bsrsv.hpp"
#include "rocsparse_bsrsv_info.hpp"
#include "rocsparse_mat_info.hpp"

#include "rocsparse.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <thread>
#include <type_traits>
#include <vector>

namespace
{
    using namespace bsrsv_test;

    // The index width the public entry points do not take.
    using other_int
        = std::conditional_t<std::is_same<rocsparse_int, int32_t>::value, int64_t, int32_t>;

    // Destroys stream, after setting the default stream back on handle.
    struct stream_guard
    {
        rocsparse_handle handle;
        hipStream_t      stream{};
        ~stream_guard()
        {
            if(stream != nullptr)
            {
                (void)rocsparse_set_stream(handle, nullptr);
                (void)hipStreamDestroy(stream);
            }
        }
    };

    // Holds stream with a host function until open() or destruction, or for 10
    // seconds at most, so that a test that waits on the stream by mistake fails
    // instead of hanging. The destructor waits for the host function, which
    // reads the gate.
    struct stream_gate
    {
        hipStream_t       stream;
        std::atomic<bool> is_open{false};

        hipError_t close()
        {
            return hipLaunchHostFunc(stream, wait, this);
        }
        void open()
        {
            is_open.store(true);
        }
        ~stream_gate()
        {
            open();
            (void)hipStreamSynchronize(stream);
        }

        static void wait(void* p)
        {
            const auto* gate     = static_cast<const stream_gate*>(p);
            const auto  deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while(!gate->is_open.load() && std::chrono::steady_clock::now() < deadline)
            {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
    };

    // Drops the diagonal block of block row missing_row from a zero-based matrix.
    // The analysis sees a structural zero there, which the solve does not.
    template <typename I, typename J>
    void remove_diagonal_block(test_matrix<I, J>& a, int32_t missing_row)
    {
        constexpr size_t  blk = static_cast<size_t>(kBlockDim) * kBlockDim;
        test_matrix<I, J> b   = a;
        b.row_ptr.assign(1, static_cast<I>(0));
        b.col_ind.clear();
        b.val.clear();
        for(int32_t row = 0; row < kMb; ++row)
        {
            for(I j = a.row_ptr[row]; j < a.row_ptr[row + 1]; ++j)
            {
                if(row == missing_row && a.col_ind[j] == static_cast<J>(row))
                {
                    continue;
                }
                b.col_ind.push_back(a.col_ind[j]);
                b.val.insert(b.val.end(),
                             a.val.begin() + blk * static_cast<size_t>(j),
                             a.val.begin() + blk * static_cast<size_t>(j + 1));
            }
            b.row_ptr.push_back(static_cast<I>(b.col_ind.size()));
        }
        a = b;
    }

    // Adds a kOffAsym block at column row - 3 to every block row of a zero-based
    // lower matrix that has one, so the transposed permutation is not a shift.
    template <typename I, typename J>
    void add_far_lower_block(test_matrix<I, J>& a)
    {
        constexpr int32_t offset = 3;
        constexpr size_t  blk    = static_cast<size_t>(kBlockDim) * kBlockDim;
        test_matrix<I, J> b      = a;
        b.row_ptr.assign(1, static_cast<I>(0));
        b.col_ind.clear();
        b.val.clear();
        for(int32_t row = 0; row < kMb; ++row)
        {
            if(row >= offset)
            {
                b.col_ind.push_back(static_cast<J>(row - offset));
                append_block(b.val, kOffAsym, a.dir);
            }
            for(I j = a.row_ptr[row]; j < a.row_ptr[row + 1]; ++j)
            {
                b.col_ind.push_back(a.col_ind[j]);
                b.val.insert(b.val.end(),
                             a.val.begin() + blk * static_cast<size_t>(j),
                             a.val.begin() + blk * static_cast<size_t>(j + 1));
            }
            b.row_ptr.push_back(static_cast<I>(b.col_ind.size()));
        }
        a = b;
    }

    test_matrix<int64_t, int64_t> widen(const test_matrix<int32_t, int32_t>& a)
    {
        test_matrix<int64_t, int64_t> b;
        b.lower = a.lower;
        b.base  = a.base;
        b.dir   = a.dir;
        b.row_ptr.assign(a.row_ptr.begin(), a.row_ptr.end());
        b.col_ind.assign(a.col_ind.begin(), a.col_ind.end());
        b.val = a.val;
        b.map.assign(a.map.begin(), a.map.end());
        return b;
    }

    // The routines whose lower analysis bsrsv reuse borrows.
    enum class donor_t
    {
        bsric0,
        bsrilu0,
        bsrsm
    };

    // One block-lower matrix with 32-bit and 64-bit indices on one handle, matrix
    // descriptor and mat_info, and a buffer large enough for every donor and for
    // bsrsv at either width, fill mode and operation. The bsrsv analyses of both
    // fill modes share one zero pivot, which is how an analysis of one width
    // retypes the pivot that another analysis left.
    class internal_level2_bsrsv_analysis_reuse : public rocsparse_ut::HandleTest
    {
    protected:
        test_matrix<int32_t, int32_t> a32;
        test_matrix<int64_t, int64_t> a64;
        std::vector<test_T>           x = make_x();

        level2::mat_descr descr;
        level2::mat_info  info;

        std::unique_ptr<rocsparse_ut::device_vector<int32_t>> d_row32;
        std::unique_ptr<rocsparse_ut::device_vector<int32_t>> d_col32;
        std::unique_ptr<rocsparse_ut::device_vector<int64_t>> d_row64;
        std::unique_ptr<rocsparse_ut::device_vector<int64_t>> d_col64;
        std::unique_ptr<rocsparse_ut::device_vector<test_T>>  d_val;
        std::unique_ptr<rocsparse_ut::device_vector<test_T>>  d_x;
        std::unique_ptr<rocsparse_ut::device_vector<test_T>>  d_y;
        std::unique_ptr<rocsparse_ut::device_vector<char>>    d_buffer;

        // With missing_row >= 0 that block row has no diagonal block, which the
        // analyses report as a structural zero. far_block adds the blocks of
        // add_far_lower_block. The arrays are moved to base afterwards, since
        // those edits assume base zero.
        void build(int32_t              missing_row = -1,
                   bool                 far_block   = false,
                   rocsparse_index_base base        = rocsparse_index_base_zero)
        {
            a32 = build_matrix<int32_t, int32_t>(true);
            if(missing_row >= 0)
            {
                remove_diagonal_block(a32, missing_row);
            }
            if(far_block)
            {
                add_far_lower_block(a32);
            }
            a32.base = base;
            for(auto& r : a32.row_ptr)
            {
                r = static_cast<int32_t>(r + base);
            }
            for(auto& c : a32.col_ind)
            {
                c = static_cast<int32_t>(c + base);
            }
            a64 = widen(a32);

            d_row32 = std::make_unique<rocsparse_ut::device_vector<int32_t>>(a32.row_ptr);
            d_col32 = std::make_unique<rocsparse_ut::device_vector<int32_t>>(a32.col_ind);
            d_row64 = std::make_unique<rocsparse_ut::device_vector<int64_t>>(a64.row_ptr);
            d_col64 = std::make_unique<rocsparse_ut::device_vector<int64_t>>(a64.col_ind);
            d_val   = std::make_unique<rocsparse_ut::device_vector<test_T>>(a32.val);
            d_x     = std::make_unique<rocsparse_ut::device_vector<test_T>>(x);
            d_y     = std::make_unique<rocsparse_ut::device_vector<test_T>>(
                std::vector<test_T>(static_cast<size_t>(kRows), static_cast<test_T>(-7)));
            ASSERT_NE(d_row32->ptr, nullptr);
            ASSERT_NE(d_col32->ptr, nullptr);
            ASSERT_NE(d_row64->ptr, nullptr);
            ASSERT_NE(d_col64->ptr, nullptr);
            ASSERT_NE(d_val->ptr, nullptr);
            ASSERT_NE(d_x->ptr, nullptr);
            ASSERT_NE(d_y->ptr, nullptr);

            ASSERT_NE(descr.d, nullptr);
            ASSERT_NE(info.d, nullptr);
            ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_non_unit),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_set_mat_index_base(descr.d, base), rocsparse_status_success);

            size_t bytes = 0;
            for(const auto fill : {rocsparse_fill_mode_lower, rocsparse_fill_mode_upper})
            {
                ASSERT_EQ(rocsparse_set_mat_fill_mode(descr.d, fill), rocsparse_status_success);
                for(const auto trans : {rocsparse_operation_none, rocsparse_operation_transpose})
                {
                    size_t b32    = 0;
                    size_t b64_32 = 0;
                    size_t b64    = 0;
                    ASSERT_EQ((buffer_size<int32_t, int32_t>(&b32, trans)),
                              rocsparse_status_success);
                    ASSERT_EQ((buffer_size<int64_t, int32_t>(&b64_32, trans)),
                              rocsparse_status_success);
                    ASSERT_EQ((buffer_size<int64_t, int64_t>(&b64, trans)),
                              rocsparse_status_success);
                    bytes = std::max({bytes, b32, b64_32, b64});
                }
            }
            ASSERT_EQ(rocsparse_set_mat_fill_mode(descr.d, rocsparse_fill_mode_lower),
                      rocsparse_status_success);
            size_t ic0_bytes  = 0;
            size_t ilu0_bytes = 0;
            size_t sm_bytes   = 0;
            ASSERT_EQ(rocsparse_sbsric0_buffer_size(handle,
                                                    rocsparse_direction_row,
                                                    kMb,
                                                    a32.nnzb(),
                                                    descr.d,
                                                    d_val->ptr,
                                                    row_ptr<rocsparse_int>(),
                                                    col_ind<rocsparse_int>(),
                                                    kBlockDim,
                                                    info.d,
                                                    &ic0_bytes),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_sbsrilu0_buffer_size(handle,
                                                     rocsparse_direction_row,
                                                     kMb,
                                                     a32.nnzb(),
                                                     descr.d,
                                                     d_val->ptr,
                                                     row_ptr<rocsparse_int>(),
                                                     col_ind<rocsparse_int>(),
                                                     kBlockDim,
                                                     info.d,
                                                     &ilu0_bytes),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_sbsrsm_buffer_size(handle,
                                                   rocsparse_direction_row,
                                                   rocsparse_operation_none,
                                                   rocsparse_operation_none,
                                                   kMb,
                                                   1,
                                                   a32.nnzb(),
                                                   descr.d,
                                                   d_val->ptr,
                                                   row_ptr<rocsparse_int>(),
                                                   col_ind<rocsparse_int>(),
                                                   kBlockDim,
                                                   info.d,
                                                   &sm_bytes),
                      rocsparse_status_success);
            bytes = std::max({bytes, ic0_bytes, ilu0_bytes, sm_bytes});

            d_buffer = std::make_unique<rocsparse_ut::device_vector<char>>(
                std::vector<char>(bytes + 1, 0));
            ASSERT_NE(d_buffer->ptr, nullptr);
        }

        template <typename I>
        const I* row_ptr() const
        {
            if constexpr(std::is_same<I, int64_t>::value)
            {
                return d_row64->ptr;
            }
            else
            {
                return d_row32->ptr;
            }
        }

        template <typename J>
        const J* col_ind() const
        {
            if constexpr(std::is_same<J, int64_t>::value)
            {
                return d_col64->ptr;
            }
            else
            {
                return d_col32->ptr;
            }
        }

        template <typename I, typename J>
        rocsparse_status buffer_size(size_t* bytes, rocsparse_operation trans)
        {
            return rocsparse::bsrsv_buffer_size_template<test_T, I, J>(handle,
                                                                       rocsparse_direction_row,
                                                                       trans,
                                                                       static_cast<J>(kMb),
                                                                       static_cast<I>(a32.nnzb()),
                                                                       descr.d,
                                                                       d_val->ptr,
                                                                       row_ptr<I>(),
                                                                       col_ind<J>(),
                                                                       kBlockDim,
                                                                       info.d,
                                                                       bytes);
        }

        // Writes into dest, or into the bsrsv container of info.d when dest
        // is null. The donors always come from info.d.
        template <typename I, typename J>
        rocsparse_status analysis(rocsparse_fill_mode       fill,
                                  rocsparse_analysis_policy policy,
                                  rocsparse_operation       trans = rocsparse_operation_none,
                                  rocsparse_bsrsv_info      dest  = nullptr)
        {
            const rocsparse_status status = rocsparse_set_mat_fill_mode(descr.d, fill);
            if(status != rocsparse_status_success)
            {
                return status;
            }
            return rocsparse::bsrsv_analysis_template<test_T, I, J>(
                handle,
                rocsparse_direction_row,
                trans,
                static_cast<J>(kMb),
                static_cast<I>(a32.nnzb()),
                descr.d,
                d_val->ptr,
                row_ptr<I>(),
                col_ind<J>(),
                kBlockDim,
                info.d,
                (dest != nullptr) ? dest : info.d->get_bsrsv_info(),
                policy,
                rocsparse_solve_policy_auto,
                d_buffer->ptr);
        }

        // Lower analysis of donor, which bsrsv reuse may borrow.
        rocsparse_status donor_analysis(donor_t donor)
        {
            const rocsparse_status status
                = rocsparse_set_mat_fill_mode(descr.d, rocsparse_fill_mode_lower);
            if(status != rocsparse_status_success)
            {
                return status;
            }
            switch(donor)
            {
            case donor_t::bsric0:
                return rocsparse_sbsric0_analysis(handle,
                                                  rocsparse_direction_row,
                                                  kMb,
                                                  a32.nnzb(),
                                                  descr.d,
                                                  d_val->ptr,
                                                  row_ptr<rocsparse_int>(),
                                                  col_ind<rocsparse_int>(),
                                                  kBlockDim,
                                                  info.d,
                                                  rocsparse_analysis_policy_force,
                                                  rocsparse_solve_policy_auto,
                                                  d_buffer->ptr);
            case donor_t::bsrilu0:
                return rocsparse_sbsrilu0_analysis(handle,
                                                   rocsparse_direction_row,
                                                   kMb,
                                                   a32.nnzb(),
                                                   descr.d,
                                                   d_val->ptr,
                                                   row_ptr<rocsparse_int>(),
                                                   col_ind<rocsparse_int>(),
                                                   kBlockDim,
                                                   info.d,
                                                   rocsparse_analysis_policy_force,
                                                   rocsparse_solve_policy_auto,
                                                   d_buffer->ptr);
            case donor_t::bsrsm:
                return rocsparse_sbsrsm_analysis(handle,
                                                 rocsparse_direction_row,
                                                 rocsparse_operation_none,
                                                 rocsparse_operation_none,
                                                 kMb,
                                                 1,
                                                 a32.nnzb(),
                                                 descr.d,
                                                 d_val->ptr,
                                                 row_ptr<rocsparse_int>(),
                                                 col_ind<rocsparse_int>(),
                                                 kBlockDim,
                                                 info.d,
                                                 rocsparse_analysis_policy_force,
                                                 rocsparse_solve_policy_auto,
                                                 d_buffer->ptr);
            }
            return rocsparse_status_internal_error;
        }

        rocsparse::trm_info_t* donor_slot(donor_t donor)
        {
            switch(donor)
            {
            case donor_t::bsric0:
                return info.d->get_bsric0_info(rocsparse_operation_none, rocsparse_fill_mode_lower);
            case donor_t::bsrilu0:
                return info.d->get_bsrilu0_info(rocsparse_operation_none,
                                                rocsparse_fill_mode_lower);
            case donor_t::bsrsm:
                return info.d->get_bsrsm_info(rocsparse_operation_none, rocsparse_fill_mode_lower);
            }
            return nullptr;
        }

        rocsparse_status donor_clear(donor_t donor)
        {
            switch(donor)
            {
            case donor_t::bsric0:
                return rocsparse_bsric0_clear(handle, info.d);
            case donor_t::bsrilu0:
                return rocsparse_bsrilu0_clear(handle, info.d);
            case donor_t::bsrsm:
                return rocsparse_bsrsm_clear(handle, info.d);
            }
            return rocsparse_status_internal_error;
        }

        // bsrsv reuse borrows the donor's analysis, and a later bsrsv force must
        // build its own analysis instead of deleting the borrowed one. The force
        // would otherwise free the borrowed analysis and allocate the new one,
        // often at the same address, so the check is that both analyses are alive
        // at once.
        void expect_force_keeps_borrowed(donor_t donor)
        {
            ASSERT_NO_FATAL_FAILURE(build());
            ASSERT_EQ(donor_analysis(donor), rocsparse_status_success);
            ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                              rocsparse_analysis_policy_reuse)),
                      rocsparse_status_success);

            rocsparse::trm_info_t* const borrowed = donor_slot(donor);
            ASSERT_NE(borrowed, nullptr);
            EXPECT_EQ(info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower),
                      borrowed);

            ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                              rocsparse_analysis_policy_force)),
                      rocsparse_status_success);
            rocsparse::trm_info_t* const own
                = info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower);
            EXPECT_NE(own, nullptr);
            EXPECT_NE(own, borrowed);
            EXPECT_EQ(donor_slot(donor), borrowed);

            ASSERT_EQ(donor_clear(donor), rocsparse_status_success);
        }

        // Block row 3 has no diagonal block. The donor's analysis finds it, and
        // the solve on the borrowed analysis must report row 3, not success. A
        // reuse that missed the donor would rebuild and report the same row, so
        // the slot must hold the donor's analysis.
        void expect_reuse_reports_structural_zero(donor_t donor)
        {
            ASSERT_NO_FATAL_FAILURE(build(3));
            ASSERT_EQ(donor_analysis(donor), rocsparse_status_success);
            ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                              rocsparse_analysis_policy_reuse)),
                      rocsparse_status_success);
            ASSERT_NE(donor_slot(donor), nullptr);
            EXPECT_EQ(info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower),
                      donor_slot(donor));
            ASSERT_EQ(solve_public(), rocsparse_status_success);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            expect_public_zero_pivot(3);
            ASSERT_EQ(donor_clear(donor), rocsparse_status_success);
        }

        // The zero pivot of a bsrsv container with rocsparse_int column indices.
        static rocsparse_int pivot_of(rocsparse_bsrsv_info container)
        {
            rocsparse_int value = -2;
            EXPECT_EQ(container->get_indextype(), rocsparse::get_indextype<rocsparse_int>());
            EXPECT_NE(container->get_position(), nullptr);
            if(container->get_position() != nullptr)
            {
                EXPECT_EQ(
                    hipMemcpy(
                        &value, container->get_position(), sizeof(value), hipMemcpyDeviceToHost),
                    hipSuccess);
            }
            return value;
        }

        // Lower solve through the analysis and pivot that container holds.
        rocsparse_status solve_container(rocsparse_bsrsv_info container)
        {
            return solve_core<rocsparse_int, rocsparse_int>(
                container->get(rocsparse_operation_none, rocsparse_fill_mode_lower),
                container->get_indextype(),
                static_cast<rocsparse_int*>(container->get_position()));
        }

        // Reuse borrows the bsric0 analysis into the bsrsv container of
        // info.d, then a force writes into a standalone destination, which
        // builds an analysis of its own and leaves the alias alone. Either side
        // can then go first. Clearing the donor hands the borrowed analysis to
        // the bsrsv container of info.d and leaves the destination's
        // analysis alone, and destroying the destination frees only its own.
        void expect_force_into_separate_destination_after_borrow(bool donor_first)
        {
            ASSERT_NO_FATAL_FAILURE(build());
            ASSERT_EQ(donor_analysis(donor_t::bsric0), rocsparse_status_success);
            ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                              rocsparse_analysis_policy_reuse)),
                      rocsparse_status_success);
            rocsparse::trm_info_t* const borrowed = donor_slot(donor_t::bsric0);
            ASSERT_NE(borrowed, nullptr);
            ASSERT_EQ(info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower),
                      borrowed);

            auto                 dest_owner = std::make_unique<_rocsparse_bsrsv_info>();
            rocsparse_bsrsv_info dest       = dest_owner.get();
            ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                              rocsparse_analysis_policy_force,
                                                              rocsparse_operation_none,
                                                              dest)),
                      rocsparse_status_success);

            rocsparse::trm_info_t* const own
                = dest->get(rocsparse_operation_none, rocsparse_fill_mode_lower);
            ASSERT_NE(own, nullptr);
            EXPECT_NE(own, borrowed);
            EXPECT_EQ(info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower),
                      borrowed);
            EXPECT_EQ(donor_slot(donor_t::bsric0), borrowed);

            if(donor_first)
            {
                ASSERT_EQ(donor_clear(donor_t::bsric0), rocsparse_status_success);
                EXPECT_EQ(
                    info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower),
                    borrowed);
                EXPECT_EQ(dest->get(rocsparse_operation_none, rocsparse_fill_mode_lower), own);
                ASSERT_EQ(solve_container(dest), rocsparse_status_success);
                expect_lower_solution();

                dest_owner.reset();
                ASSERT_EQ((solve_stored<rocsparse_int, rocsparse_int>()), rocsparse_status_success);
                expect_lower_solution();
            }
            else
            {
                dest_owner.reset();
                EXPECT_EQ(donor_slot(donor_t::bsric0), borrowed);
                EXPECT_EQ(
                    info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower),
                    borrowed);
                ASSERT_EQ((solve_stored<rocsparse_int, rocsparse_int>()), rocsparse_status_success);
                expect_lower_solution();

                ASSERT_EQ(donor_clear(donor_t::bsric0), rocsparse_status_success);
                ASSERT_EQ((solve_stored<rocsparse_int, rocsparse_int>()), rocsparse_status_success);
                expect_lower_solution();
            }
        }

        // Lower solve through bsrsv_solve_core, with the analysis and pivot given
        // explicitly. y is reset first.
        template <typename I, typename J>
        rocsparse_status solve_core(rocsparse::trm_info_t* trm,
                                    rocsparse_indextype    pivot_type,
                                    J*                     pivot,
                                    rocsparse_operation    trans = rocsparse_operation_none)
        {
            if(hipMemcpy(
                   d_y->ptr,
                   std::vector<test_T>(static_cast<size_t>(kRows), static_cast<test_T>(-7)).data(),
                   sizeof(test_T) * kRows,
                   hipMemcpyHostToDevice)
               != hipSuccess)
            {
                return rocsparse_status_internal_error;
            }
            const rocsparse_status status
                = rocsparse_set_mat_fill_mode(descr.d, rocsparse_fill_mode_lower);
            if(status != rocsparse_status_success)
            {
                return status;
            }
            const test_T alpha = kAlpha;
            return rocsparse::bsrsv_solve_core<test_T, I, J>(handle,
                                                             rocsparse_direction_row,
                                                             trans,
                                                             static_cast<J>(kMb),
                                                             static_cast<I>(a32.nnzb()),
                                                             &alpha,
                                                             descr.d,
                                                             d_val->ptr,
                                                             row_ptr<I>(),
                                                             col_ind<J>(),
                                                             kBlockDim,
                                                             trm,
                                                             pivot_type,
                                                             pivot,
                                                             d_x->ptr,
                                                             d_y->ptr,
                                                             rocsparse_solve_policy_auto,
                                                             d_buffer->ptr);
        }

        // The same solve with the lower analysis and the pivot that mat_info holds.
        template <typename I, typename J>
        rocsparse_status solve_stored()
        {
            auto* container = info.d->get_bsrsv_info();
            return solve_core<I, J>(
                info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower),
                container->get_indextype(),
                static_cast<J*>(container->get_position()));
        }

        rocsparse_status solve_public(rocsparse_fill_mode fill = rocsparse_fill_mode_lower)
        {
            const rocsparse_status status = rocsparse_set_mat_fill_mode(descr.d, fill);
            if(status != rocsparse_status_success)
            {
                return status;
            }
            const test_T alpha = kAlpha;
            return rocsparse_sbsrsv_solve(handle,
                                          rocsparse_direction_row,
                                          rocsparse_operation_none,
                                          kMb,
                                          a32.nnzb(),
                                          &alpha,
                                          descr.d,
                                          d_val->ptr,
                                          row_ptr<rocsparse_int>(),
                                          col_ind<rocsparse_int>(),
                                          kBlockDim,
                                          info.d,
                                          d_x->ptr,
                                          d_y->ptr,
                                          rocsparse_solve_policy_auto,
                                          d_buffer->ptr);
        }

        void expect_lower_solution()
        {
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            expect_solution(
                rocsparse_ut::to_host(*d_y),
                reference(a32, true, rocsparse_operation_none, rocsparse_diag_type_non_unit));
        }

        rocsparse_indextype pivot_type()
        {
            return info.d->get_bsrsv_info()->get_indextype();
        }

        // The shared pivot, read with type J, which it must have.
        template <typename J>
        J stored_pivot()
        {
            auto* container = info.d->get_bsrsv_info();
            EXPECT_EQ(container->get_indextype(), rocsparse::get_indextype<J>());
            J value = 0;
            EXPECT_NE(container->get_position(), nullptr);
            if(container->get_position() != nullptr)
            {
                EXPECT_EQ(
                    hipMemcpy(&value, container->get_position(), sizeof(J), hipMemcpyDeviceToHost),
                    hipSuccess);
            }
            return value;
        }

        void expect_public_zero_pivot(rocsparse_int row)
        {
            rocsparse_int position = -2;
            EXPECT_EQ(rocsparse_bsrsv_zero_pivot(handle, info.d, &position),
                      rocsparse_status_zero_pivot);
            EXPECT_EQ(position, row);
        }

        void expect_public_no_zero_pivot()
        {
            rocsparse_int position = -2;
            EXPECT_EQ(rocsparse_bsrsv_zero_pivot(handle, info.d, &position),
                      rocsparse_status_success);
            EXPECT_EQ(position, -1);
        }

        // Copies val into the device values of the matrix.
        void set_values(const std::vector<test_T>& val)
        {
            ASSERT_EQ(val.size(), a32.val.size());
            ASSERT_EQ(
                hipMemcpy(
                    d_val->ptr, val.data(), sizeof(test_T) * val.size(), hipMemcpyHostToDevice),
                hipSuccess);
        }

        // The values of the matrix with a zero first scalar diagonal in block
        // row `row`, which a non-unit lower solve reports as a numerical zero.
        std::vector<test_T> singular_values(int32_t row) const
        {
            constexpr size_t    blk = static_cast<size_t>(kBlockDim) * kBlockDim;
            const int32_t       b   = static_cast<int32_t>(a32.base);
            std::vector<test_T> val = a32.val;
            for(int32_t j = a32.row_ptr[row] - b; j < a32.row_ptr[row + 1] - b; ++j)
            {
                if(a32.col_ind[j] - b == row)
                {
                    val[blk * static_cast<size_t>(j)] = static_cast<test_T>(0);
                }
            }
            return val;
        }

        // What runs with a unit diagonal on the upper analysis between the
        // non-unit lower analysis and the non-unit lower solve.
        enum class upper_step_t
        {
            reuse,
            analysis,
            solve
        };

        // Block row 3 has no diagonal block. A unit upper analysis, then a
        // non-unit lower analysis, which records the structural zero in the
        // pivot the two share. The unit step on the upper analysis clears that
        // pivot, so the non-unit lower solve must report the structural zero of
        // its own analysis again.
        void expect_non_unit_solve_after_unit_upper_step(upper_step_t step)
        {
            ASSERT_NO_FATAL_FAILURE(build(3));
            ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_unit),
                      rocsparse_status_success);
            ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_upper,
                                                              rocsparse_analysis_policy_force)),
                      rocsparse_status_success);
            ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_non_unit),
                      rocsparse_status_success);
            ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                              rocsparse_analysis_policy_force)),
                      rocsparse_status_success);
            expect_public_zero_pivot(3);

            ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_unit),
                      rocsparse_status_success);
            switch(step)
            {
            case upper_step_t::reuse:
                ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_upper,
                                                                  rocsparse_analysis_policy_reuse)),
                          rocsparse_status_success);
                break;
            case upper_step_t::analysis:
                ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_upper,
                                                                  rocsparse_analysis_policy_force)),
                          rocsparse_status_success);
                break;
            case upper_step_t::solve:
                ASSERT_EQ(solve_public(rocsparse_fill_mode_upper), rocsparse_status_success);
                ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
                break;
            }
            expect_public_no_zero_pivot();

            ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_non_unit),
                      rocsparse_status_success);
            ASSERT_EQ(solve_public(), rocsparse_status_success);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            expect_public_zero_pivot(3);
        }

        // Transposed analysis and solve of the lower matrix through the core
        // entry, checked against the host solve of A^T y = kAlpha x.
        template <typename I, typename J>
        void expect_core_transpose()
        {
            SCOPED_TRACE(::testing::Message() << "I " << sizeof(I) * 8 << " J " << sizeof(J) * 8);
            ASSERT_EQ((analysis<I, J>(rocsparse_fill_mode_lower,
                                      rocsparse_analysis_policy_force,
                                      rocsparse_operation_transpose)),
                      rocsparse_status_success);
            auto* container = info.d->get_bsrsv_info();
            ASSERT_EQ((solve_core<I, J>(info.d->get_bsrsv_info(rocsparse_operation_transpose,
                                                               rocsparse_fill_mode_lower),
                                        container->get_indextype(),
                                        static_cast<J*>(container->get_position()),
                                        rocsparse_operation_transpose)),
                      rocsparse_status_success);
            ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
            expect_solution(
                rocsparse_ut::to_host(*d_y),
                reference(a32, true, rocsparse_operation_transpose, rocsparse_diag_type_non_unit));
            EXPECT_EQ(stored_pivot<J>(), std::numeric_limits<J>::max());
        }
    };
}

TEST_F(internal_level2_bsrsv_analysis_reuse, force_keeps_borrowed_bsric0_analysis)
{
    expect_force_keeps_borrowed(donor_t::bsric0);
}

TEST_F(internal_level2_bsrsv_analysis_reuse, force_keeps_borrowed_bsrilu0_analysis)
{
    expect_force_keeps_borrowed(donor_t::bsrilu0);
}

TEST_F(internal_level2_bsrsv_analysis_reuse, force_keeps_borrowed_bsrsm_analysis)
{
    expect_force_keeps_borrowed(donor_t::bsrsm);
}

TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_borrowed_bsric0_solves)
{
    ASSERT_NO_FATAL_FAILURE(build());
    ASSERT_EQ(donor_analysis(donor_t::bsric0), rocsparse_status_success);
    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_reuse)),
              rocsparse_status_success);
    ASSERT_EQ(solve_public(), rocsparse_status_success);
    expect_lower_solution();

    rocsparse_int position = -2;
    EXPECT_EQ(rocsparse_bsrsv_zero_pivot(handle, info.d, &position), rocsparse_status_success);
    ASSERT_EQ(rocsparse_bsric0_clear(handle, info.d), rocsparse_status_success);
}

TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_borrowed_bsric0_structural_zero_reported)
{
    expect_reuse_reports_structural_zero(donor_t::bsric0);
}

TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_borrowed_bsrilu0_structural_zero_reported)
{
    expect_reuse_reports_structural_zero(donor_t::bsrilu0);
}

TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_borrowed_bsrsm_structural_zero_reported)
{
    expect_reuse_reports_structural_zero(donor_t::bsrsm);
}

// The analysis goes to a standalone container, which no mat_info holds.
// trm_t::uncouple would not see an alias stored there, so reuse must not
// borrow the bsric0 analysis. The destination builds its own,
// which finds the structural zero itself, and the bsrsv container of the
// mat_info stays empty. The destination's analysis survives the donor's clear
// and goes with the destination.
TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_into_separate_destination_builds_own_analysis)
{
    ASSERT_NO_FATAL_FAILURE(build(3));
    ASSERT_EQ(donor_analysis(donor_t::bsric0), rocsparse_status_success);

    auto                 dest_owner = std::make_unique<_rocsparse_bsrsv_info>();
    rocsparse_bsrsv_info dest       = dest_owner.get();

    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_reuse,
                                                      rocsparse_operation_none,
                                                      dest)),
              rocsparse_status_success);
    rocsparse::trm_info_t* const own
        = dest->get(rocsparse_operation_none, rocsparse_fill_mode_lower);
    ASSERT_NE(own, nullptr);
    EXPECT_NE(own, donor_slot(donor_t::bsric0));
    EXPECT_EQ(info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower), nullptr);
    EXPECT_EQ(pivot_of(dest), 3);

    ASSERT_EQ(donor_clear(donor_t::bsric0), rocsparse_status_success);
    EXPECT_EQ(dest->get(rocsparse_operation_none, rocsparse_fill_mode_lower), own);
    ASSERT_EQ(solve_container(dest), rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_EQ(pivot_of(dest), 3);
}

TEST_F(internal_level2_bsrsv_analysis_reuse,
       force_into_separate_destination_after_borrow_donor_first)
{
    expect_force_into_separate_destination_after_borrow(true);
}

TEST_F(internal_level2_bsrsv_analysis_reuse,
       force_into_separate_destination_after_borrow_destination_first)
{
    expect_force_into_separate_destination_after_borrow(false);
}

// The extra block at column r - 3 makes the transposed permutation more than a
// shift, so a gather launched with the narrow index types at a 64-bit width
// reads the wrong values.
TEST_F(internal_level2_bsrsv_analysis_reuse, solve_core_transpose_all_widths)
{
    ASSERT_NO_FATAL_FAILURE(build(-1, true));
    ASSERT_NO_FATAL_FAILURE((expect_core_transpose<int32_t, int32_t>()));
    ASSERT_NO_FATAL_FAILURE((expect_core_transpose<int64_t, int32_t>()));
    ASSERT_NO_FATAL_FAILURE((expect_core_transpose<int64_t, int64_t>()));
}

// An analysis at one width, then at another, on the same mat_info. The pivot
// type follows the latest analysis, and a solve of that width succeeds.
TEST_F(internal_level2_bsrsv_analysis_reuse, mixed_width_retypes_pivot_and_solves)
{
    ASSERT_NO_FATAL_FAILURE(build());
    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_force)),
              rocsparse_status_success);
    EXPECT_EQ(pivot_type(), rocsparse::get_indextype<rocsparse_int>());

    ASSERT_EQ((analysis<other_int, other_int>(rocsparse_fill_mode_lower,
                                              rocsparse_analysis_policy_force)),
              rocsparse_status_success);
    EXPECT_EQ(pivot_type(), rocsparse::get_indextype<other_int>());
    // The public entry reads the pivot as rocsparse_int, so a pivot of the other
    // width is rejected.
    EXPECT_EQ(solve_public(), rocsparse_status_invalid_value);
    ASSERT_EQ((solve_stored<other_int, other_int>()), rocsparse_status_success);
    ASSERT_NO_FATAL_FAILURE(expect_lower_solution());
    EXPECT_EQ(stored_pivot<other_int>(), std::numeric_limits<other_int>::max());

    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_force)),
              rocsparse_status_success);
    EXPECT_EQ(pivot_type(), rocsparse::get_indextype<rocsparse_int>());
    ASSERT_EQ(solve_public(), rocsparse_status_success);
    ASSERT_NO_FATAL_FAILURE(expect_lower_solution());
}

// An upper i32 analysis retypes the shared pivot. Until the lower i64 analysis
// is reused, an i64 solve rejects that i32 pivot, and the reuse gives it an i64
// pivot again.
TEST_F(internal_level2_bsrsv_analysis_reuse, mixed_width_own_reuse_retypes_pivot)
{
    ASSERT_NO_FATAL_FAILURE(build());
    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    ASSERT_EQ(
        (analysis<int32_t, int32_t>(rocsparse_fill_mode_upper, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    EXPECT_EQ(pivot_type(), rocsparse_indextype_i32);
    EXPECT_EQ((solve_stored<int64_t, int64_t>()), rocsparse_status_invalid_value);

    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_reuse)),
        rocsparse_status_success);
    EXPECT_EQ(pivot_type(), rocsparse_indextype_i64);
    ASSERT_EQ((solve_stored<int64_t, int64_t>()), rocsparse_status_success);
    ASSERT_NO_FATAL_FAILURE(expect_lower_solution());
    EXPECT_EQ(stored_pivot<int64_t>(), std::numeric_limits<int64_t>::max());
}

// Block row 3 has no diagonal block, a structural zero that only the analysis
// records, in the shared pivot. The upper i32 analysis replaces that pivot with
// an i32 one, so the reuse of the lower i64 analysis has to record the zero
// again in an i64 pivot.
TEST_F(internal_level2_bsrsv_analysis_reuse, mixed_width_own_reuse_keeps_structural_zero)
{
    ASSERT_NO_FATAL_FAILURE(build(3));
    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    EXPECT_EQ(stored_pivot<int64_t>(), 3);
    ASSERT_EQ(
        (analysis<int32_t, int32_t>(rocsparse_fill_mode_upper, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    EXPECT_EQ(stored_pivot<int32_t>(), 3);

    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_reuse)),
        rocsparse_status_success);
    EXPECT_EQ(stored_pivot<int64_t>(), 3);
    ASSERT_EQ((solve_stored<int64_t, int64_t>()), rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_EQ(stored_pivot<int64_t>(), 3);
}

// Block row 3 has no diagonal block, which the non-unit analysis records in the
// i64 pivot. A unit-diagonal solve removes that structural zero, so it must
// reset all 64 bits of the pivot to the no-pivot value.
TEST_F(internal_level2_bsrsv_analysis_reuse, solve_core_unit_diagonal_resets_i64_pivot)
{
    ASSERT_NO_FATAL_FAILURE(build(3));
    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    EXPECT_EQ(stored_pivot<int64_t>(), 3);

    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_unit),
              rocsparse_status_success);
    ASSERT_EQ((solve_stored<int64_t, int64_t>()), rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_EQ(stored_pivot<int64_t>(), std::numeric_limits<int64_t>::max());
    expect_solution(rocsparse_ut::to_host(*d_y),
                    reference(a32, true, rocsparse_operation_none, rocsparse_diag_type_unit));
}

// bsrsv_solve_core must reject an analysis whose row-pointer or column-index
// width differs from the solve's, one width at a time, even when the pivot it
// is given has the solve's type J.
TEST_F(internal_level2_bsrsv_analysis_reuse, solve_core_rejects_analysis_of_other_width)
{
    ASSERT_NO_FATAL_FAILURE(build());
    rocsparse_ut::device_vector<int32_t> d_pivot32(
        std::vector<int32_t>{std::numeric_limits<int32_t>::max()});
    rocsparse_ut::device_vector<int64_t> d_pivot64(
        std::vector<int64_t>{std::numeric_limits<int64_t>::max()});
    ASSERT_NE(d_pivot32.ptr, nullptr);
    ASSERT_NE(d_pivot64.ptr, nullptr);

    const auto lower = [this]() {
        return info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower);
    };

    ASSERT_EQ(
        (analysis<int64_t, int32_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    // Only I differs.
    EXPECT_EQ((solve_core<int32_t, int32_t>(lower(), rocsparse_indextype_i32, d_pivot32.ptr)),
              rocsparse_status_invalid_value);
    // Only J differs.
    EXPECT_EQ((solve_core<int64_t, int64_t>(lower(), rocsparse_indextype_i64, d_pivot64.ptr)),
              rocsparse_status_invalid_value);

    ASSERT_EQ(
        (analysis<int32_t, int32_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    // Only I differs.
    EXPECT_EQ((solve_core<int64_t, int32_t>(lower(), rocsparse_indextype_i32, d_pivot32.ptr)),
              rocsparse_status_invalid_value);

    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    // Only J differs.
    EXPECT_EQ((solve_core<int64_t, int32_t>(lower(), rocsparse_indextype_i32, d_pivot32.ptr)),
              rocsparse_status_invalid_value);
}

// Reuse of an analysis that differs from the reuse in one index width rebuilds
// it. In both cases the pivot already has the reuse's type J, so the pivot type
// alone does not force the rebuild.
TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_rebuilds_analysis_of_other_width)
{
    ASSERT_NO_FATAL_FAILURE(build());
    const auto lower = [this]() {
        return info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower);
    };

    // Only I differs.
    ASSERT_EQ(
        (analysis<int32_t, int32_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    ASSERT_EQ(
        (analysis<int64_t, int32_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_reuse)),
        rocsparse_status_success);
    ASSERT_NE(lower(), nullptr);
    EXPECT_EQ(lower()->get_offset_indextype(), rocsparse_indextype_i64);
    EXPECT_EQ(lower()->get_index_indextype(), rocsparse_indextype_i32);
    ASSERT_EQ((solve_stored<int64_t, int32_t>()), rocsparse_status_success);
    ASSERT_NO_FATAL_FAILURE(expect_lower_solution());

    // Only J differs. The upper i64 analysis leaves an i64 pivot.
    ASSERT_EQ(
        (analysis<int64_t, int32_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_upper, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    EXPECT_EQ(pivot_type(), rocsparse_indextype_i64);
    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_reuse)),
        rocsparse_status_success);
    ASSERT_NE(lower(), nullptr);
    EXPECT_EQ(lower()->get_offset_indextype(), rocsparse_indextype_i64);
    EXPECT_EQ(lower()->get_index_indextype(), rocsparse_indextype_i64);
    ASSERT_EQ((solve_stored<int64_t, int64_t>()), rocsparse_status_success);
    ASSERT_NO_FATAL_FAILURE(expect_lower_solution());
}

// An analysis of the other fill mode at the other width leaves a pivot of that
// width. Reuse of the lower rocsparse_int bsric0 analysis must drop it and build
// a rocsparse_int pivot that holds the structural zero at block row 3.
TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_drops_mismatched_pivot)
{
    ASSERT_NO_FATAL_FAILURE(build(3));
    ASSERT_EQ((analysis<other_int, other_int>(rocsparse_fill_mode_upper,
                                              rocsparse_analysis_policy_force)),
              rocsparse_status_success);
    EXPECT_EQ(pivot_type(), rocsparse::get_indextype<other_int>());

    ASSERT_EQ(donor_analysis(donor_t::bsric0), rocsparse_status_success);
    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_reuse)),
              rocsparse_status_success);
    EXPECT_EQ(pivot_type(), rocsparse::get_indextype<rocsparse_int>());

    ASSERT_EQ(solve_public(), rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    expect_public_zero_pivot(3);
    ASSERT_EQ(rocsparse_bsric0_clear(handle, info.d), rocsparse_status_success);
}

// Block row 3 has no diagonal block. A unit-diagonal solve resets the pivot to
// "no pivot", so the next non-unit reuse of the same analysis must record the
// structural zero again.
TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_after_unit_solve_reports_structural_zero)
{
    ASSERT_NO_FATAL_FAILURE(build(3));
    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_force)),
              rocsparse_status_success);
    expect_public_zero_pivot(3);

    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_unit),
              rocsparse_status_success);
    ASSERT_EQ(solve_public(), rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    rocsparse_int position = -2;
    EXPECT_EQ(rocsparse_bsrsv_zero_pivot(handle, info.d, &position), rocsparse_status_success);
    EXPECT_EQ(position, -1);

    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_non_unit),
              rocsparse_status_success);
    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_reuse)),
              rocsparse_status_success);
    expect_public_zero_pivot(3);
    ASSERT_EQ(solve_public(), rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    expect_public_zero_pivot(3);
}

// The same at the 64-bit index types, through the core entries.
TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_after_unit_solve_reports_structural_zero_i64)
{
    ASSERT_NO_FATAL_FAILURE(build(3));
    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    EXPECT_EQ(stored_pivot<int64_t>(), 3);

    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_unit),
              rocsparse_status_success);
    ASSERT_EQ((solve_stored<int64_t, int64_t>()), rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_EQ(stored_pivot<int64_t>(), std::numeric_limits<int64_t>::max());

    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_non_unit),
              rocsparse_status_success);
    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_reuse)),
        rocsparse_status_success);
    EXPECT_EQ(stored_pivot<int64_t>(), 3);
}

TEST_F(internal_level2_bsrsv_analysis_reuse, non_unit_solve_after_unit_upper_reuse_reports_zero)
{
    expect_non_unit_solve_after_unit_upper_step(upper_step_t::reuse);
}

TEST_F(internal_level2_bsrsv_analysis_reuse, non_unit_solve_after_unit_upper_analysis_reports_zero)
{
    expect_non_unit_solve_after_unit_upper_step(upper_step_t::analysis);
}

TEST_F(internal_level2_bsrsv_analysis_reuse, non_unit_solve_after_unit_upper_solve_reports_zero)
{
    expect_non_unit_solve_after_unit_upper_step(upper_step_t::solve);
}

// The reuse case at the 64-bit index types, through the core entries.
TEST_F(internal_level2_bsrsv_analysis_reuse, non_unit_solve_after_unit_upper_reuse_reports_zero_i64)
{
    ASSERT_NO_FATAL_FAILURE(build(3));
    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_unit),
              rocsparse_status_success);
    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_upper, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_non_unit),
              rocsparse_status_success);
    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    EXPECT_EQ(stored_pivot<int64_t>(), 3);

    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_unit),
              rocsparse_status_success);
    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_upper, rocsparse_analysis_policy_reuse)),
        rocsparse_status_success);
    EXPECT_EQ(stored_pivot<int64_t>(), std::numeric_limits<int64_t>::max());

    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_non_unit),
              rocsparse_status_success);
    ASSERT_EQ((solve_stored<int64_t, int64_t>()), rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_EQ(stored_pivot<int64_t>(), 3);
}

// Block row 3 has no diagonal block. A unit-diagonal bsrsm analysis records no
// structural zero in the bsrsm pivot, so a non-unit bsrsv reuse that borrows
// its analysis must find the zero itself.
TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_of_unit_bsrsm_analysis_reports_structural_zero)
{
    ASSERT_NO_FATAL_FAILURE(build(3));
    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_unit),
              rocsparse_status_success);
    ASSERT_EQ(donor_analysis(donor_t::bsrsm), rocsparse_status_success);
    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_non_unit),
              rocsparse_status_success);

    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_reuse)),
              rocsparse_status_success);
    ASSERT_NE(donor_slot(donor_t::bsrsm), nullptr);
    EXPECT_EQ(info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower),
              donor_slot(donor_t::bsrsm));
    expect_public_zero_pivot(3);
    ASSERT_EQ(donor_clear(donor_t::bsrsm), rocsparse_status_success);
}

// Block row 6 has no diagonal block, and a bsrsm solve on values with a zero
// on the diagonal of block row 2 adds that numerical zero to the bsrsm pivot.
// After the values are fixed, a bsrsv reuse that borrows the bsrsm analysis
// must report only the structural zero.
TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_of_bsrsm_analysis_drops_numerical_zero)
{
    constexpr int32_t structural_row = 6;
    constexpr int32_t numerical_row  = 2;
    constexpr size_t  blk            = static_cast<size_t>(kBlockDim) * kBlockDim;
    ASSERT_NO_FATAL_FAILURE(build(structural_row));
    ASSERT_EQ(donor_analysis(donor_t::bsrsm), rocsparse_status_success);

    std::vector<test_T> singular = a32.val;
    for(int32_t j = a32.row_ptr[numerical_row]; j < a32.row_ptr[numerical_row + 1]; ++j)
    {
        if(a32.col_ind[j] == numerical_row)
        {
            singular[blk * static_cast<size_t>(j)] = static_cast<test_T>(0);
        }
    }
    rocsparse_ut::device_vector<test_T> d_singular(singular);
    ASSERT_NE(d_singular.ptr, nullptr);

    const test_T alpha = kAlpha;
    ASSERT_EQ(rocsparse_sbsrsm_solve(handle,
                                     rocsparse_direction_row,
                                     rocsparse_operation_none,
                                     rocsparse_operation_none,
                                     kMb,
                                     1,
                                     a32.nnzb(),
                                     &alpha,
                                     descr.d,
                                     d_singular.ptr,
                                     row_ptr<rocsparse_int>(),
                                     col_ind<rocsparse_int>(),
                                     kBlockDim,
                                     info.d,
                                     d_x->ptr,
                                     kRows,
                                     d_y->ptr,
                                     kRows,
                                     rocsparse_solve_policy_auto,
                                     d_buffer->ptr),
              rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    rocsparse_int position = -2;
    EXPECT_EQ(rocsparse_bsrsm_zero_pivot(handle, info.d, &position), rocsparse_status_zero_pivot);
    EXPECT_EQ(position, numerical_row);

    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_reuse)),
              rocsparse_status_success);
    ASSERT_NE(donor_slot(donor_t::bsrsm), nullptr);
    EXPECT_EQ(info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower),
              donor_slot(donor_t::bsrsm));
    expect_public_zero_pivot(structural_row);
    ASSERT_EQ(solve_public(), rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    expect_public_zero_pivot(structural_row);
    ASSERT_EQ(donor_clear(donor_t::bsrsm), rocsparse_status_success);
}

// A solve on values with a zero on the first scalar diagonal of block row 2
// reports that numerical zero in the bsrsv pivot. Once the values are fixed,
// the next solve on the same analysis reports no zero pivot, with or without a
// reuse of the analysis in between.
TEST_F(internal_level2_bsrsv_analysis_reuse, corrected_numerical_zero_is_dropped)
{
    constexpr int32_t numerical_row = 2;
    ASSERT_NO_FATAL_FAILURE(build());
    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_force)),
              rocsparse_status_success);
    expect_public_no_zero_pivot();

    for(const bool reuse : {false, true})
    {
        SCOPED_TRACE(::testing::Message() << "reuse " << reuse);
        ASSERT_NO_FATAL_FAILURE(set_values(singular_values(numerical_row)));
        ASSERT_EQ(solve_public(), rocsparse_status_success);
        ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
        expect_public_zero_pivot(numerical_row);

        ASSERT_NO_FATAL_FAILURE(set_values(a32.val));
        if(reuse)
        {
            ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                              rocsparse_analysis_policy_reuse)),
                      rocsparse_status_success);
            expect_public_no_zero_pivot();
        }
        ASSERT_EQ(solve_public(), rocsparse_status_success);
        ASSERT_NO_FATAL_FAILURE(expect_lower_solution());
        expect_public_no_zero_pivot();
    }
}

// The rebuilt pivot is in the index base of the matrix: with base one, the
// missing diagonal block of block row 3 is reported as 4, on a reuse of the
// stored analysis and on a reuse that borrows the bsric0 analysis.
TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_reports_structural_zero_in_base_one)
{
    ASSERT_NO_FATAL_FAILURE(build(3, false, rocsparse_index_base_one));
    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_force)),
              rocsparse_status_success);
    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_reuse)),
              rocsparse_status_success);
    expect_public_zero_pivot(4);

    ASSERT_EQ(rocsparse_bsrsv_clear(handle, info.d), rocsparse_status_success);
    ASSERT_EQ(donor_analysis(donor_t::bsric0), rocsparse_status_success);
    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_reuse)),
              rocsparse_status_success);
    EXPECT_EQ(info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower),
              donor_slot(donor_t::bsric0));
    expect_public_zero_pivot(4);
    ASSERT_EQ(donor_clear(donor_t::bsric0), rocsparse_status_success);
}

// The structural zeros are rebuilt by a grid-stride loop. With the grid clamped
// to one block of 256 threads, the missing diagonal block of block row 256 is
// only visited on the second stride, by the reuse and by the solve. Base one,
// at (i64, i32).
TEST_F(internal_level2_bsrsv_analysis_reuse, rebuild_strides_over_clamped_grid)
{
    constexpr int32_t mb          = 300;
    constexpr int32_t missing_row = 256;
    constexpr int32_t base        = 1;
    constexpr int32_t no_pivot    = std::numeric_limits<int32_t>::max();

    // Block lower bidiagonal, without the diagonal block of missing_row.
    std::vector<int64_t> row_ptr(1, base);
    std::vector<int32_t> col_ind;
    std::vector<test_T>  val;
    for(int32_t row = 0; row < mb; ++row)
    {
        if(row > 0)
        {
            col_ind.push_back(row - 1 + base);
            append_block(val, kOffDiag, rocsparse_direction_row);
        }
        if(row != missing_row)
        {
            col_ind.push_back(row + base);
            append_diag_block(val, true, false, rocsparse_direction_row);
        }
        row_ptr.push_back(static_cast<int64_t>(col_ind.size()) + base);
    }
    const int64_t nnzb = static_cast<int64_t>(col_ind.size());

    rocsparse_ut::device_vector<int64_t> d_row(row_ptr);
    rocsparse_ut::device_vector<int32_t> d_col(col_ind);
    rocsparse_ut::device_vector<test_T>  d_v(val);
    rocsparse_ut::device_vector<test_T>  d_xs(
        std::vector<test_T>(static_cast<size_t>(mb) * kBlockDim, static_cast<test_T>(1)));
    rocsparse_ut::device_vector<test_T> d_ys(
        std::vector<test_T>(static_cast<size_t>(mb) * kBlockDim, static_cast<test_T>(0)));
    ASSERT_NE(d_row.ptr, nullptr);
    ASSERT_NE(d_col.ptr, nullptr);
    ASSERT_NE(d_v.ptr, nullptr);
    ASSERT_NE(d_xs.ptr, nullptr);
    ASSERT_NE(d_ys.ptr, nullptr);

    ASSERT_EQ(rocsparse_set_mat_index_base(descr.d, rocsparse_index_base_one),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_set_mat_fill_mode(descr.d, rocsparse_fill_mode_lower),
              rocsparse_status_success);
    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_non_unit),
              rocsparse_status_success);

    size_t bytes = 0;
    ASSERT_EQ(
        (rocsparse::bsrsv_buffer_size_template<test_T, int64_t, int32_t>(handle,
                                                                         rocsparse_direction_row,
                                                                         rocsparse_operation_none,
                                                                         mb,
                                                                         nnzb,
                                                                         descr.d,
                                                                         d_v.ptr,
                                                                         d_row.ptr,
                                                                         d_col.ptr,
                                                                         kBlockDim,
                                                                         info.d,
                                                                         &bytes)),
        rocsparse_status_success);
    rocsparse_ut::device_vector<char> d_buf(std::vector<char>(bytes + 1, 0));
    ASSERT_NE(d_buf.ptr, nullptr);

    const auto analyze = [&](rocsparse_analysis_policy policy) {
        return rocsparse::bsrsv_analysis_template<test_T, int64_t, int32_t>(
            handle,
            rocsparse_direction_row,
            rocsparse_operation_none,
            mb,
            nnzb,
            descr.d,
            d_v.ptr,
            d_row.ptr,
            d_col.ptr,
            kBlockDim,
            info.d,
            info.d->get_bsrsv_info(),
            policy,
            rocsparse_solve_policy_auto,
            d_buf.ptr);
    };
    const auto solve = [&]() {
        const test_T alpha     = 1;
        auto*        container = info.d->get_bsrsv_info();
        return rocsparse::bsrsv_solve_core<test_T, int64_t, int32_t>(
            handle,
            rocsparse_direction_row,
            rocsparse_operation_none,
            mb,
            nnzb,
            &alpha,
            descr.d,
            d_v.ptr,
            d_row.ptr,
            d_col.ptr,
            kBlockDim,
            container->get(rocsparse_operation_none, rocsparse_fill_mode_lower),
            container->get_indextype(),
            static_cast<int32_t*>(container->get_position()),
            d_xs.ptr,
            d_ys.ptr,
            rocsparse_solve_policy_auto,
            d_buf.ptr);
    };

    ASSERT_EQ(analyze(rocsparse_analysis_policy_force), rocsparse_status_success);
    EXPECT_EQ(stored_pivot<int32_t>(), missing_row + base);

    rocsparse_ut::ScopedMaxGridSizeX clamp(handle, 1);

    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_unit),
              rocsparse_status_success);
    ASSERT_EQ(analyze(rocsparse_analysis_policy_reuse), rocsparse_status_success);
    EXPECT_EQ(stored_pivot<int32_t>(), no_pivot);
    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_non_unit),
              rocsparse_status_success);
    ASSERT_EQ(analyze(rocsparse_analysis_policy_reuse), rocsparse_status_success);
    EXPECT_EQ(stored_pivot<int32_t>(), missing_row + base);

    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_unit),
              rocsparse_status_success);
    ASSERT_EQ(solve(), rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_EQ(stored_pivot<int32_t>(), no_pivot);
    ASSERT_EQ(rocsparse_set_mat_diag_type(descr.d, rocsparse_diag_type_non_unit),
              rocsparse_status_success);
    ASSERT_EQ(solve(), rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    EXPECT_EQ(stored_pivot<int32_t>(), missing_row + base);
}

// The analysis is blocking with respect to the host, on a non-blocking stream
// as well, so the pivot is read right after the reuse without a synchronize.
TEST_F(internal_level2_bsrsv_analysis_reuse, reuse_on_non_blocking_stream_is_blocking)
{
    stream_guard guard{handle};

    ASSERT_NO_FATAL_FAILURE(build(3));
    ASSERT_EQ(hipStreamCreateWithFlags(&guard.stream, hipStreamNonBlocking), hipSuccess);
    ASSERT_EQ(rocsparse_set_stream(handle, guard.stream), rocsparse_status_success);

    ASSERT_EQ(donor_analysis(donor_t::bsric0), rocsparse_status_success);
    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_reuse)),
              rocsparse_status_success);
    EXPECT_EQ(hipStreamQuery(guard.stream), hipSuccess);
    EXPECT_EQ(stored_pivot<rocsparse_int>(), 3);

    ASSERT_EQ(solve_public(), rocsparse_status_success);
    ASSERT_EQ(hipStreamSynchronize(guard.stream), hipSuccess);
    expect_public_zero_pivot(3);
    ASSERT_EQ(donor_clear(donor_t::bsric0), rocsparse_status_success);
}

// The only bsrsv slot borrows the bsric0 analysis, so clearing bsrsv deletes no
// analysis and does not wait for the device. A gate holds the non-blocking
// stream, so the solve, which resets the zero pivot, is still queued when the
// clear releases that pivot. The clear must release it in the order of the
// handle stream, without waiting for the solve: the retained bsrsv container
// has no pivot left right after the clear. Once that container goes, an
// allocation of the pivot size on another stream must not get memory that the
// queued solve still writes.
TEST_F(internal_level2_bsrsv_analysis_reuse, clear_right_after_solve_on_non_blocking_stream)
{
    struct stream_owner
    {
        hipStream_t stream{};
        ~stream_owner()
        {
            if(stream != nullptr)
            {
                (void)hipStreamDestroy(stream);
            }
        }
    };

    stream_guard guard{handle};
    stream_owner other;

    ASSERT_NO_FATAL_FAILURE(build());
    ASSERT_EQ(hipStreamCreateWithFlags(&guard.stream, hipStreamNonBlocking), hipSuccess);
    ASSERT_EQ(hipStreamCreateWithFlags(&other.stream, hipStreamNonBlocking), hipSuccess);
    ASSERT_EQ(rocsparse_set_stream(handle, guard.stream), rocsparse_status_success);

    ASSERT_EQ(donor_analysis(donor_t::bsric0), rocsparse_status_success);
    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_reuse)),
              rocsparse_status_success);
    ASSERT_NE(donor_slot(donor_t::bsric0), nullptr);
    ASSERT_EQ(info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower),
              donor_slot(donor_t::bsric0));

    std::shared_ptr<_rocsparse_bsrsv_info> retained = info.d->get_shared_bsrsv_info();
    ASSERT_NE(retained->get_position(), nullptr);

    stream_gate gate{guard.stream};
    ASSERT_EQ(gate.close(), hipSuccess);
    ASSERT_EQ(solve_public(), rocsparse_status_success);
    ASSERT_EQ(rocsparse_bsrsv_clear(handle, info.d), rocsparse_status_success);
    EXPECT_EQ(retained->get_position(), nullptr);
    EXPECT_EQ(hipStreamQuery(guard.stream), hipErrorNotReady);
    (void)hipGetLastError();
    retained.reset();

    // The gate opens before any stream is waited on, since the pool may make
    // the probe allocation wait for the free queued behind the gate.
    constexpr int64_t probe_fill = 0x5A5A5A5A5A5A5A5A;
    void*             probe      = nullptr;
    ASSERT_EQ(hipMallocAsync(&probe, sizeof(int64_t), other.stream), hipSuccess);
    ASSERT_EQ(hipMemsetAsync(probe, 0x5A, sizeof(int64_t), other.stream), hipSuccess);

    gate.open();
    ASSERT_EQ(hipStreamSynchronize(guard.stream), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(other.stream), hipSuccess);
    int64_t probe_value = 0;
    EXPECT_EQ(hipMemcpy(&probe_value, probe, sizeof(int64_t), hipMemcpyDeviceToHost), hipSuccess);
    EXPECT_EQ(probe_value, probe_fill);
    EXPECT_EQ(hipFreeAsync(probe, other.stream), hipSuccess);
    ASSERT_EQ(hipStreamSynchronize(other.stream), hipSuccess);

    ASSERT_NO_FATAL_FAILURE(expect_lower_solution());
    EXPECT_EQ(info.d->find_bsrsv_info(), nullptr);
    ASSERT_NE(donor_slot(donor_t::bsric0), nullptr);

    // The bsric0 analysis still serves a new reuse.
    ASSERT_EQ((analysis<rocsparse_int, rocsparse_int>(rocsparse_fill_mode_lower,
                                                      rocsparse_analysis_policy_reuse)),
              rocsparse_status_success);
    EXPECT_EQ(info.d->get_bsrsv_info(rocsparse_operation_none, rocsparse_fill_mode_lower),
              donor_slot(donor_t::bsric0));
    ASSERT_EQ(solve_public(), rocsparse_status_success);
    ASSERT_NO_FATAL_FAILURE(expect_lower_solution());
    expect_public_no_zero_pivot();
    ASSERT_EQ(donor_clear(donor_t::bsric0), rocsparse_status_success);
}

// Both mat_info objects hold an (i64, i64) lower and an (i32, i32) upper
// analysis. The lower one is built last in the source and the upper one last in
// the destination, so the two pivots have the same batch count and different
// types. The copy must give the destination the i64 pivot of the source, with
// the structural zero at block row 3, so that a solve of the copied lower
// analysis accepts it.
TEST_F(internal_level2_bsrsv_analysis_reuse, copy_mat_info_retypes_pivot)
{
    ASSERT_NO_FATAL_FAILURE(build(3));
    level2::mat_info dst;
    ASSERT_NE(dst.d, nullptr);
    const rocsparse_bsrsv_info src_bsrsv = info.d->get_bsrsv_info();
    const rocsparse_bsrsv_info dst_bsrsv = dst.d->get_bsrsv_info();

    ASSERT_EQ(
        (analysis<int32_t, int32_t>(rocsparse_fill_mode_upper, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    ASSERT_EQ(
        (analysis<int64_t, int64_t>(rocsparse_fill_mode_lower, rocsparse_analysis_policy_force)),
        rocsparse_status_success);
    EXPECT_EQ(stored_pivot<int64_t>(), 3);

    ASSERT_EQ((analysis<int64_t, int64_t>(rocsparse_fill_mode_lower,
                                          rocsparse_analysis_policy_force,
                                          rocsparse_operation_none,
                                          dst_bsrsv)),
              rocsparse_status_success);
    ASSERT_EQ((analysis<int32_t, int32_t>(rocsparse_fill_mode_upper,
                                          rocsparse_analysis_policy_force,
                                          rocsparse_operation_none,
                                          dst_bsrsv)),
              rocsparse_status_success);
    ASSERT_EQ(dst_bsrsv->get_indextype(), rocsparse_indextype_i32);
    ASSERT_EQ(dst_bsrsv->get_batch_count(), src_bsrsv->get_batch_count());

    ASSERT_EQ(rocsparse_copy_mat_info(dst.d, info.d), rocsparse_status_success);
    ASSERT_EQ(dst.d->get_bsrsv_info(), dst_bsrsv);
    EXPECT_EQ(dst_bsrsv->get_indextype(), rocsparse_indextype_i64);
    ASSERT_NE(dst_bsrsv->get_position(), nullptr);
    int64_t pivot = 0;
    ASSERT_EQ(hipMemcpy(&pivot, dst_bsrsv->get_position(), sizeof(pivot), hipMemcpyDeviceToHost),
              hipSuccess);
    EXPECT_EQ(pivot, 3);

    ASSERT_EQ((solve_core<int64_t, int64_t>(
                  dst_bsrsv->get(rocsparse_operation_none, rocsparse_fill_mode_lower),
                  dst_bsrsv->get_indextype(),
                  static_cast<int64_t*>(dst_bsrsv->get_position()))),
              rocsparse_status_success);
    ASSERT_EQ(hipDeviceSynchronize(), hipSuccess);
    ASSERT_EQ(hipMemcpy(&pivot, dst_bsrsv->get_position(), sizeof(pivot), hipMemcpyDeviceToHost),
              hipSuccess);
    EXPECT_EQ(pivot, 3);
}

// An analysis that returns before it analyzes anything, for mb == 0 or an
// invalid argument, must not create the bsrsv container of info.
TEST_F(internal_level2_bsrsv_analysis_reuse, analysis_without_work_creates_no_container)
{
    level2::mat_info fresh;
    ASSERT_NE(fresh.d, nullptr);
    for(const auto policy : {rocsparse_analysis_policy_reuse, rocsparse_analysis_policy_force})
    {
        EXPECT_EQ(rocsparse_sbsrsv_analysis(handle,
                                            rocsparse_direction_row,
                                            rocsparse_operation_none,
                                            0,
                                            0,
                                            descr.d,
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            kBlockDim,
                                            fresh.d,
                                            policy,
                                            rocsparse_solve_policy_auto,
                                            nullptr),
                  rocsparse_status_success);
        EXPECT_EQ(rocsparse_sbsrsv_analysis(handle,
                                            rocsparse_direction_row,
                                            rocsparse_operation_none,
                                            kMb,
                                            0,
                                            descr.d,
                                            nullptr,
                                            nullptr,
                                            nullptr,
                                            0,
                                            fresh.d,
                                            policy,
                                            rocsparse_solve_policy_auto,
                                            nullptr),
                  rocsparse_status_invalid_size);
    }
    EXPECT_EQ(fresh.d->find_bsrsv_info(), nullptr);
}

// An analysis written into a standalone destination does not create the bsrsv
// container of info either.
TEST_F(internal_level2_bsrsv_analysis_reuse,
       analysis_into_separate_destination_creates_no_container)
{
    ASSERT_NO_FATAL_FAILURE(build());
    auto dest_owner = std::make_unique<_rocsparse_bsrsv_info>();
    for(const auto policy : {rocsparse_analysis_policy_force, rocsparse_analysis_policy_reuse})
    {
        ASSERT_EQ(
            (analysis<int32_t, int32_t>(
                rocsparse_fill_mode_lower, policy, rocsparse_operation_none, dest_owner.get())),
            rocsparse_status_success);
    }
    EXPECT_NE(dest_owner->get(rocsparse_operation_none, rocsparse_fill_mode_lower), nullptr);
    EXPECT_EQ(info.d->find_bsrsv_info(), nullptr);
}
