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
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */

//
// Shape validation of the generic routines. Descriptors whose shapes do not fit the operation
// must return rocsparse_status_invalid_size in every stage. Without the check, the routines
// take the missing size from another descriptor and access memory out of bounds.
//
// Each test first runs all stages with matching shapes, which must succeed, and then changes
// one dimension at a time. The buffers are far larger than any shape used here, so a routine
// that misses a check does not corrupt memory in this test.
//
#include "unit_test_utils.hpp"

#include <functional>
#include <string>
#include <utility>
#include <vector>

using namespace rocsparse_ut;

namespace
{
    constexpr rocsparse_indextype  IT   = rocsparse_indextype_i32;
    constexpr rocsparse_index_base BASE = rocsparse_index_base_zero;
    constexpr rocsparse_datatype   DT   = rocsparse_datatype_f32_r;
    constexpr rocsparse_operation  NONE = rocsparse_operation_none;
    constexpr rocsparse_operation  TR   = rocsparse_operation_transpose;
    constexpr rocsparse_direction  DIR  = rocsparse_direction_row;

    // Block dimension of the BSR and blocked ELL matrices.
    constexpr int64_t BD = 2;

    constexpr size_t NUM_ENTRIES = 1024;
    constexpr size_t BUFFER_SIZE = 1 << 20;

    // The calls of one routine, one per stage, in the order in which they have to run.
    using Stages = std::vector<std::pair<std::string, std::function<rocsparse_status()>>>;

    void expect_stages(const std::string& what, const Stages& stages, rocsparse_status expected)
    {
        for(const auto& stage : stages)
        {
            EXPECT_EQ(stage.second(), expected) << what << ", stage " << stage.first;
        }
    }

    void expect_valid(const std::string& what, const Stages& stages)
    {
        expect_stages(what, stages, rocsparse_status_success);
    }

    void expect_invalid(const std::string& what, const Stages& stages)
    {
        expect_stages(what, stages, rocsparse_status_invalid_size);
    }
}

class GenericShapes : public HandleTest
{
protected:
    device_vector<int32_t> zeros{std::vector<int32_t>(NUM_ENTRIES, 0)};
    device_vector<int32_t> iota{make_iota()};
    device_vector<float>   val{std::vector<float>(NUM_ENTRIES, 0.0f)};
    device_vector<float>   ones{std::vector<float>(NUM_ENTRIES, 1.0f)};
    device_vector<float>   identity_blocks{make_identity_blocks()};
    device_vector<char>    buffer{BUFFER_SIZE};

    float  alpha = 1.0f;
    float  beta  = 1.0f;
    size_t size  = 0;

    std::vector<rocsparse_spmat_descr> spmats;
    std::vector<rocsparse_dnmat_descr> dnmats;
    std::vector<rocsparse_dnvec_descr> dnvecs;
    std::vector<rocsparse_spvec_descr> spvecs;

    static std::vector<int32_t> make_iota()
    {
        std::vector<int32_t> v(NUM_ENTRIES);
        for(size_t i = 0; i < NUM_ENTRIES; ++i)
        {
            v[i] = static_cast<int32_t>(i);
        }
        return v;
    }

    static std::vector<float> make_identity_blocks()
    {
        std::vector<float> v(NUM_ENTRIES, 0.0f);
        for(size_t i = 0; i < NUM_ENTRIES; i += BD * BD)
        {
            v[i] = v[i + BD * BD - 1] = 1.0f;
        }
        return v;
    }

    void TearDown() override
    {
        for(auto d : spmats)
        {
            EXPECT_EQ(rocsparse_destroy_spmat_descr(d), rocsparse_status_success);
        }
        for(auto d : dnmats)
        {
            EXPECT_EQ(rocsparse_destroy_dnmat_descr(d), rocsparse_status_success);
        }
        for(auto d : dnvecs)
        {
            EXPECT_EQ(rocsparse_destroy_dnvec_descr(d), rocsparse_status_success);
        }
        for(auto d : spvecs)
        {
            EXPECT_EQ(rocsparse_destroy_spvec_descr(d), rocsparse_status_success);
        }
        HandleTest::TearDown();
    }

    // A matrix without non-zeros. The number of rows and columns is in scalars for every format,
    // so they must be multiples of the block dimension for BSR.
    rocsparse_spmat_descr
        spmat(rocsparse_format format, int64_t m, int64_t n, int64_t block_dim = BD)
    {
        rocsparse_spmat_descr d      = nullptr;
        rocsparse_status      status = rocsparse_status_not_implemented;
        switch(format)
        {
        case rocsparse_format_coo:
            status = rocsparse_create_coo_descr(&d, m, n, 0, zeros, zeros, val, IT, BASE, DT);
            break;
        case rocsparse_format_coo_aos:
            status = rocsparse_create_coo_aos_descr(&d, m, n, 0, zeros, val, IT, BASE, DT);
            break;
        case rocsparse_format_csr:
            status = rocsparse_create_csr_descr(&d, m, n, 0, zeros, zeros, val, IT, IT, BASE, DT);
            break;
        case rocsparse_format_csc:
            status = rocsparse_create_csc_descr(&d, m, n, 0, zeros, zeros, val, IT, IT, BASE, DT);
            break;
        case rocsparse_format_ell:
            status = rocsparse_create_ell_descr(&d, m, n, zeros, val, 0, IT, BASE, DT);
            break;
        case rocsparse_format_bell:
            status = rocsparse_create_bell_descr(
                &d, m, n, DIR, block_dim, 0, zeros, val, IT, BASE, DT);
            break;
        case rocsparse_format_bsr:
            EXPECT_TRUE(m % block_dim == 0 && n % block_dim == 0);
            status = rocsparse_create_bsr_descr(&d,
                                                m / block_dim,
                                                n / block_dim,
                                                0,
                                                DIR,
                                                block_dim,
                                                zeros,
                                                zeros,
                                                val,
                                                IT,
                                                IT,
                                                BASE,
                                                DT);
            break;
        case rocsparse_format_sell:
            status = rocsparse_create_sell_descr(
                &d, m, n, 0, 2, 0, zeros, zeros, val, IT, IT, BASE, DT);
            break;
        }
        EXPECT_EQ(status, rocsparse_status_success) << "format " << format;
        spmats.push_back(d);
        return d;
    }

    // An m x n matrix, n >= m, with ones on the diagonal. m and n are in scalars.
    rocsparse_spmat_descr
        identity(rocsparse_format format, int64_t m, int64_t n, int64_t block_dim = BD)
    {
        rocsparse_spmat_descr d = nullptr;
        if(format == rocsparse_format_bsr)
        {
            EXPECT_EQ(rocsparse_create_bsr_descr(&d,
                                                 m / block_dim,
                                                 n / block_dim,
                                                 m / block_dim,
                                                 DIR,
                                                 block_dim,
                                                 iota,
                                                 iota,
                                                 identity_blocks,
                                                 IT,
                                                 IT,
                                                 BASE,
                                                 DT),
                      rocsparse_status_success);
        }
        else
        {
            EXPECT_EQ(rocsparse_create_csr_descr(&d, m, n, m, iota, iota, ones, IT, IT, BASE, DT),
                      rocsparse_status_success);
        }
        spmats.push_back(d);
        return d;
    }

    rocsparse_dnmat_descr
        dnmat(int64_t m, int64_t n, rocsparse_order order = rocsparse_order_column)
    {
        rocsparse_dnmat_descr d  = nullptr;
        const int64_t         ld = (order == rocsparse_order_column) ? m : n;
        EXPECT_EQ(rocsparse_create_dnmat_descr(&d, m, n, ld, val, DT, order),
                  rocsparse_status_success);
        dnmats.push_back(d);
        return d;
    }

    // op(result) is m x n.
    rocsparse_dnmat_descr op_dnmat(rocsparse_operation op,
                                   int64_t             m,
                                   int64_t             n,
                                   rocsparse_order     order = rocsparse_order_column)
    {
        return (op == NONE) ? dnmat(m, n, order) : dnmat(n, m, order);
    }

    rocsparse_dnvec_descr dnvec(int64_t n)
    {
        rocsparse_dnvec_descr d = nullptr;
        EXPECT_EQ(rocsparse_create_dnvec_descr(&d, n, val, DT), rocsparse_status_success);
        dnvecs.push_back(d);
        return d;
    }

    rocsparse_spvec_descr spvec(int64_t n)
    {
        rocsparse_spvec_descr d = nullptr;
        EXPECT_EQ(rocsparse_create_spvec_descr(&d, n, 1, zeros, val, IT, BASE, DT),
                  rocsparse_status_success);
        spvecs.push_back(d);
        return d;
    }
};

// ===========================================================================
// Level 1: the sparse and the dense vector have the same size
// ===========================================================================
TEST_F(GenericShapes, level1)
{
    float result = 0.0f;
    auto  stages = [&](int64_t x_size, int64_t y_size) -> Stages {
        const auto x = spvec(x_size);
        const auto y = dnvec(y_size);
        return {{"axpby", [=] { return rocsparse_axpby(handle, &alpha, x, &beta, y); }},
                {"gather", [=] { return rocsparse_gather(handle, y, x); }},
                {"scatter", [=] { return rocsparse_scatter(handle, x, y); }},
                {"rot", [=] { return rocsparse_rot(handle, &alpha, &beta, x, y); }},
                {"spvv buffer size",
                 [=, &result] {
                     return rocsparse_spvv(handle, NONE, x, y, &result, DT, &size, nullptr);
                 }},
                {"spvv compute", [=, &result] {
                     return rocsparse_spvv(handle, NONE, x, y, &result, DT, &size, buffer);
                 }}};
    };

    expect_valid("matching", stages(6, 6));
    expect_invalid("dense vector too short", stages(6, 5));
    expect_invalid("dense vector too long", stages(6, 7));
}

// ===========================================================================
// SpMV: x has the columns and y has the rows of op(A)
// ===========================================================================
TEST_F(GenericShapes, spmv)
{
    auto stages = [&](rocsparse_operation   op,
                      rocsparse_spmat_descr A,
                      int64_t               x_size,
                      int64_t               y_size) -> Stages {
        const auto x    = dnvec(x_size);
        const auto y    = dnvec(y_size);
        auto       call = [=](rocsparse_spmv_stage stage, void* temp) {
            return rocsparse_spmv(handle,
                                  op,
                                  &alpha,
                                  A,
                                  x,
                                  &beta,
                                  y,
                                  DT,
                                  rocsparse_spmv_alg_default,
                                  stage,
                                  &size,
                                  temp);
        };
        return {{"buffer size", [=] { return call(rocsparse_spmv_stage_buffer_size, nullptr); }},
                {"preprocess", [=] { return call(rocsparse_spmv_stage_preprocess, buffer); }},
                {"compute", [=] { return call(rocsparse_spmv_stage_compute, buffer); }}};
    };

    for(auto format : {rocsparse_format_coo,
                       rocsparse_format_coo_aos,
                       rocsparse_format_csr,
                       rocsparse_format_csc,
                       rocsparse_format_ell,
                       rocsparse_format_bsr})
    {
        for(auto op : {NONE, TR})
        {
            const std::string what
                = "format " + std::to_string(format) + ", operation " + std::to_string(op);
            const auto    A = spmat(format, 4, 6);
            const int64_t m = (op == NONE) ? 4 : 6;
            const int64_t n = (op == NONE) ? 6 : 4;

            expect_valid(what + ", matching", stages(op, A, n, m));
            expect_invalid(what + ", x too short", stages(op, A, n - 1, m));
            expect_invalid(what + ", x too long", stages(op, A, n + 1, m));
            expect_invalid(what + ", y too short", stages(op, A, n, m - 1));
            expect_invalid(what + ", y too long", stages(op, A, n, m + 1));
        }
    }

    // The descriptor of a BSR matrix counts blocks, but the vectors count scalars.
    expect_invalid("BSR, sizes in blocks", stages(NONE, spmat(rocsparse_format_bsr, 4, 6), 3, 2));
}

TEST_F(GenericShapes, v2_spmv)
{
    std::vector<rocsparse_spmv_descr> descrs;

    // z_size is the size of an extra vector, or 0 for none.
    auto stages = [&](rocsparse_operation op,
                      rocsparse_format    format,
                      int64_t             x_size,
                      int64_t             y_size,
                      int64_t             z_size       = 0,
                      int32_t             enable_extra = 1) -> Stages {
        const auto A = spmat(format, 4, 6);
        const auto x = dnvec(x_size);
        const auto y = dnvec(y_size);

        rocsparse_spmv_descr descr = nullptr;
        EXPECT_EQ(rocsparse_create_spmv_descr(&descr), rocsparse_status_success);
        descrs.push_back(descr);

        const rocsparse_spmv_alg alg = rocsparse_spmv_alg_default;
        auto set = [&](rocsparse_spmv_input input, const void* data, size_t data_size) {
            EXPECT_EQ(rocsparse_spmv_set_input(handle, descr, input, data, data_size, nullptr),
                      rocsparse_status_success)
                << "input " << input;
        };
        set(rocsparse_spmv_input_alg, &alg, sizeof(alg));
        set(rocsparse_spmv_input_operation, &op, sizeof(op));
        set(rocsparse_spmv_input_scalar_datatype, &DT, sizeof(DT));
        set(rocsparse_spmv_input_compute_datatype, &DT, sizeof(DT));
        if(z_size > 0)
        {
            rocsparse_const_dnvec_descr z     = dnvec(z_size);
            rocsparse_const_dnvec_descr gamma = dnvec(1);
            EXPECT_EQ(rocsparse_spmv_set_extra(handle, descr, 1, gamma, &z, nullptr),
                      rocsparse_status_success);
            set(rocsparse_spmv_input_enable_extra, &enable_extra, sizeof(enable_extra));
        }

        auto buffer_size = [=](rocsparse_v2_spmv_stage stage) {
            return rocsparse_v2_spmv_buffer_size(handle, descr, A, x, y, stage, &size, nullptr);
        };
        auto call = [=](rocsparse_v2_spmv_stage stage) {
            return rocsparse_v2_spmv(
                handle, descr, &alpha, A, x, &beta, y, stage, BUFFER_SIZE, buffer, nullptr);
        };

        Stages s;
        // The buffer size does not depend on the extra vectors.
        if(z_size == 0)
        {
            s.push_back({"analysis buffer size",
                         [=] { return buffer_size(rocsparse_v2_spmv_stage_analysis); }});
        }
        s.push_back({"analysis", [=] { return call(rocsparse_v2_spmv_stage_analysis); }});
        if(z_size == 0)
        {
            s.push_back({"compute buffer size",
                         [=] { return buffer_size(rocsparse_v2_spmv_stage_compute); }});
        }
        s.push_back({"compute", [=] { return call(rocsparse_v2_spmv_stage_compute); }});
        return s;
    };

    for(auto format : {rocsparse_format_coo,
                       rocsparse_format_coo_aos,
                       rocsparse_format_csr,
                       rocsparse_format_csc,
                       rocsparse_format_ell,
                       rocsparse_format_bsr,
                       rocsparse_format_sell})
    {
        for(auto op : {NONE, TR})
        {
            const std::string what
                = "format " + std::to_string(format) + ", operation " + std::to_string(op);
            const int64_t m = (op == NONE) ? 4 : 6;
            const int64_t n = (op == NONE) ? 6 : 4;

            expect_valid(what + ", matching", stages(op, format, n, m));
            expect_invalid(what + ", x too short", stages(op, format, n - 1, m));
            expect_invalid(what + ", x too long", stages(op, format, n + 1, m));
            expect_invalid(what + ", y too short", stages(op, format, n, m - 1));
            expect_invalid(what + ", y too long", stages(op, format, n, m + 1));
        }
    }

    const rocsparse_format csr = rocsparse_format_csr;
    expect_valid("extra vector, matching", stages(NONE, csr, 6, 4, 4));
    expect_invalid("extra vector too short", stages(NONE, csr, 6, 4, 3));
    expect_invalid("extra vector too long", stages(NONE, csr, 6, 4, 5));
    expect_valid("disabled extra vector", stages(NONE, csr, 6, 4, 3, 0));

    for(auto descr : descrs)
    {
        EXPECT_EQ(rocsparse_destroy_spmv_descr(descr), rocsparse_status_success);
    }
}

// ===========================================================================
// Triangular solves with one right-hand side: A is square, x and y have its size
// ===========================================================================
TEST_F(GenericShapes, spsv)
{
    auto stages = [&](int64_t n, int64_t x_size, int64_t y_size) -> Stages {
        const auto A    = identity(rocsparse_format_csr, 4, n);
        const auto x    = dnvec(x_size);
        const auto y    = dnvec(y_size);
        auto       call = [=](rocsparse_spsv_stage stage, void* temp) {
            return rocsparse_spsv(
                handle, NONE, &alpha, A, x, y, DT, rocsparse_spsv_alg_default, stage, &size, temp);
        };
        return {{"buffer size", [=] { return call(rocsparse_spsv_stage_buffer_size, nullptr); }},
                {"preprocess", [=] { return call(rocsparse_spsv_stage_preprocess, buffer); }},
                {"compute", [=] { return call(rocsparse_spsv_stage_compute, buffer); }}};
    };

    expect_valid("matching", stages(4, 4, 4));
    expect_invalid("A not square", stages(5, 4, 4));
    expect_invalid("x too short", stages(4, 3, 4));
    expect_invalid("x too long", stages(4, 5, 4));
    expect_invalid("y too short", stages(4, 4, 3));
    expect_invalid("y too long", stages(4, 4, 5));
}

TEST_F(GenericShapes, spitsv)
{
    rocsparse_int nmaxiter[1] = {4};
    float         tol[1]      = {1.0e-3f};
    float         history[8]  = {};

    auto stages = [&](int64_t n, int64_t x_size, int64_t y_size) -> Stages {
        const auto A    = identity(rocsparse_format_csr, 4, n);
        const auto x    = dnvec(x_size);
        const auto y    = dnvec(y_size);
        auto       call = [=, &nmaxiter, &tol, &history](rocsparse_spitsv_stage stage, void* temp) {
            nmaxiter[0] = 4;
            return rocsparse_spitsv(handle,
                                    nmaxiter,
                                    tol,
                                    history,
                                    NONE,
                                    &alpha,
                                    A,
                                    x,
                                    y,
                                    DT,
                                    rocsparse_spitsv_alg_default,
                                    stage,
                                    &size,
                                    temp);
        };
        return {{"buffer size", [=] { return call(rocsparse_spitsv_stage_buffer_size, nullptr); }},
                {"preprocess", [=] { return call(rocsparse_spitsv_stage_preprocess, buffer); }},
                {"compute", [=] { return call(rocsparse_spitsv_stage_compute, buffer); }}};
    };

    expect_valid("matching", stages(4, 4, 4));
    expect_invalid("A not square", stages(5, 4, 4));
    expect_invalid("x too short", stages(4, 3, 4));
    expect_invalid("x too long", stages(4, 5, 4));
    expect_invalid("y too short", stages(4, 4, 3));
    expect_invalid("y too long", stages(4, 4, 5));
}

TEST_F(GenericShapes, sptrsv)
{
    std::vector<rocsparse_sptrsv_descr> descrs;

    auto stages = [&](int64_t n, int64_t x_size, int64_t y_size) -> Stages {
        const auto A = identity(rocsparse_format_csr, 4, n);
        const auto x = dnvec(x_size);
        const auto y = dnvec(y_size);

        rocsparse_sptrsv_descr descr = nullptr;
        EXPECT_EQ(rocsparse_create_sptrsv_descr(&descr), rocsparse_status_success);
        descrs.push_back(descr);

        const rocsparse_sptrsv_alg      alg    = rocsparse_sptrsv_alg_default;
        const rocsparse_operation       op     = NONE;
        const rocsparse_analysis_policy policy = rocsparse_analysis_policy_force;
        auto set = [&](rocsparse_sptrsv_input input, const void* data, size_t data_size) {
            EXPECT_EQ(rocsparse_sptrsv_set_input(handle, descr, input, data, data_size, nullptr),
                      rocsparse_status_success)
                << "input " << input;
        };
        set(rocsparse_sptrsv_input_alg, &alg, sizeof(alg));
        set(rocsparse_sptrsv_input_operation, &op, sizeof(op));
        set(rocsparse_sptrsv_input_scalar_datatype, &DT, sizeof(DT));
        set(rocsparse_sptrsv_input_compute_datatype, &DT, sizeof(DT));
        set(rocsparse_sptrsv_input_analysis_policy, &policy, sizeof(policy));
        set(rocsparse_sptrsv_input_scalar_alpha, &alpha, sizeof(&alpha));

        auto buffer_size = [=](rocsparse_sptrsv_stage stage) {
            return rocsparse_sptrsv_buffer_size(handle, descr, A, x, y, stage, &size, nullptr);
        };
        auto call = [=](rocsparse_sptrsv_stage stage) {
            return rocsparse_sptrsv(handle, descr, A, x, y, stage, BUFFER_SIZE, buffer, nullptr);
        };
        return {
            {"analysis buffer size", [=] { return buffer_size(rocsparse_sptrsv_stage_analysis); }},
            {"analysis", [=] { return call(rocsparse_sptrsv_stage_analysis); }},
            {"compute buffer size", [=] { return buffer_size(rocsparse_sptrsv_stage_compute); }},
            {"compute", [=] { return call(rocsparse_sptrsv_stage_compute); }}};
    };

    expect_valid("matching", stages(4, 4, 4));
    expect_invalid("A not square", stages(5, 4, 4));
    expect_invalid("x too short", stages(4, 3, 4));
    expect_invalid("x too long", stages(4, 5, 4));
    expect_invalid("y too short", stages(4, 4, 3));
    expect_invalid("y too long", stages(4, 4, 5));

    for(auto descr : descrs)
    {
        EXPECT_EQ(rocsparse_destroy_sptrsv_descr(descr), rocsparse_status_success);
    }
}

// ===========================================================================
// Triangular solves with several right-hand sides: A is square, the solution and op(B) have
// its rows and the same columns
// ===========================================================================
TEST_F(GenericShapes, spsm)
{
    for(auto op_B : {NONE, TR})
    {
        // A is 4 x n, op(B) is mb x nb and C is mc x nc.
        auto stages = [&](int64_t n, int64_t mb, int64_t nb, int64_t mc, int64_t nc) -> Stages {
            const auto A    = identity(rocsparse_format_csr, 4, n);
            const auto B    = op_dnmat(op_B, mb, nb);
            const auto C    = dnmat(mc, nc);
            auto       call = [=](rocsparse_spsm_stage stage, void* temp) {
                return rocsparse_spsm(handle,
                                      NONE,
                                      op_B,
                                      &alpha,
                                      A,
                                      B,
                                      C,
                                      DT,
                                      rocsparse_spsm_alg_default,
                                      stage,
                                      &size,
                                      temp);
            };
            return {
                {"buffer size", [=] { return call(rocsparse_spsm_stage_buffer_size, nullptr); }},
                {"preprocess", [=] { return call(rocsparse_spsm_stage_preprocess, buffer); }},
                {"compute", [=] { return call(rocsparse_spsm_stage_compute, buffer); }}};
        };

        const std::string what = "operation B " + std::to_string(op_B);
        expect_valid(what + ", matching", stages(4, 4, 3, 4, 3));
        expect_invalid(what + ", A not square", stages(5, 4, 3, 4, 3));
        expect_invalid(what + ", B with too few rows", stages(4, 3, 3, 4, 3));
        expect_invalid(what + ", B with too few columns", stages(4, 4, 2, 4, 3));
        expect_invalid(what + ", C with too few rows", stages(4, 4, 3, 3, 3));
        expect_invalid(what + ", C with too few columns", stages(4, 4, 3, 4, 2));
        expect_invalid(what + ", C with too many rows", stages(4, 4, 3, 5, 3));
    }
}

TEST_F(GenericShapes, sptrsm)
{
    std::vector<rocsparse_sptrsm_descr> descrs;

    for(auto op_X : {NONE, TR})
    {
        // A is 4 x n, op(X) is mx x nx and Y is my x ny.
        auto stages = [&](int64_t n, int64_t mx, int64_t nx, int64_t my, int64_t ny) -> Stages {
            const auto A = identity(rocsparse_format_csr, 4, n);
            const auto X = op_dnmat(op_X, mx, nx);
            const auto Y = dnmat(my, ny);

            rocsparse_sptrsm_descr descr = nullptr;
            EXPECT_EQ(rocsparse_create_sptrsm_descr(&descr), rocsparse_status_success);
            descrs.push_back(descr);

            const rocsparse_sptrsm_alg      alg    = rocsparse_sptrsm_alg_default;
            const rocsparse_operation       op_A   = NONE;
            const rocsparse_analysis_policy policy = rocsparse_analysis_policy_force;
            auto set = [&](rocsparse_sptrsm_input input, const void* data, size_t data_size) {
                EXPECT_EQ(
                    rocsparse_sptrsm_set_input(handle, descr, input, data, data_size, nullptr),
                    rocsparse_status_success)
                    << "input " << input;
            };
            set(rocsparse_sptrsm_input_alg, &alg, sizeof(alg));
            set(rocsparse_sptrsm_input_operation_A, &op_A, sizeof(op_A));
            set(rocsparse_sptrsm_input_operation_X, &op_X, sizeof(op_X));
            set(rocsparse_sptrsm_input_scalar_datatype, &DT, sizeof(DT));
            set(rocsparse_sptrsm_input_compute_datatype, &DT, sizeof(DT));
            set(rocsparse_sptrsm_input_analysis_policy, &policy, sizeof(policy));
            set(rocsparse_sptrsm_input_scalar_alpha, &alpha, sizeof(&alpha));

            auto buffer_size = [=](rocsparse_sptrsm_stage stage) {
                return rocsparse_sptrsm_buffer_size(handle, descr, A, X, Y, stage, &size, nullptr);
            };
            auto call = [=](rocsparse_sptrsm_stage stage) {
                return rocsparse_sptrsm(
                    handle, descr, A, X, Y, stage, BUFFER_SIZE, buffer, nullptr);
            };
            return {{"analysis buffer size",
                     [=] { return buffer_size(rocsparse_sptrsm_stage_analysis); }},
                    {"analysis", [=] { return call(rocsparse_sptrsm_stage_analysis); }},
                    {"compute buffer size",
                     [=] { return buffer_size(rocsparse_sptrsm_stage_compute); }},
                    {"compute", [=] { return call(rocsparse_sptrsm_stage_compute); }}};
        };

        const std::string what = "operation X " + std::to_string(op_X);
        expect_valid(what + ", matching", stages(4, 4, 3, 4, 3));
        expect_invalid(what + ", A not square", stages(5, 4, 3, 4, 3));
        expect_invalid(what + ", X with too few rows", stages(4, 3, 3, 4, 3));
        expect_invalid(what + ", X with too few columns", stages(4, 4, 2, 4, 3));
        expect_invalid(what + ", Y with too few rows", stages(4, 4, 3, 3, 3));
        expect_invalid(what + ", Y with too few columns", stages(4, 4, 3, 4, 2));
        expect_invalid(what + ", Y with too many rows", stages(4, 4, 3, 5, 3));
    }

    for(auto descr : descrs)
    {
        EXPECT_EQ(rocsparse_destroy_sptrsm_descr(descr), rocsparse_status_success);
    }
}

// ===========================================================================
// SpMM: C has the rows of op(A) and the columns of op(B)
// ===========================================================================
TEST_F(GenericShapes, spmm)
{
    struct Case
    {
        rocsparse_format    format;
        rocsparse_operation op_A;
        int64_t             m;
        int64_t             n;
    };

    // Transposed ELL and blocked ELL matrices are not supported. The block dimension of a blocked
    // ELL matrix does not have to divide its number of rows.
    const std::vector<Case> cases = {{rocsparse_format_coo, NONE, 4, 6},
                                     {rocsparse_format_coo, TR, 4, 6},
                                     {rocsparse_format_csr, NONE, 4, 6},
                                     {rocsparse_format_csr, TR, 4, 6},
                                     {rocsparse_format_csc, NONE, 4, 6},
                                     {rocsparse_format_csc, TR, 4, 6},
                                     {rocsparse_format_bsr, NONE, 4, 6},
                                     {rocsparse_format_bell, NONE, 4, 6},
                                     {rocsparse_format_bell, NONE, 5, 6}};

    for(const auto& c : cases)
    {
        for(auto op_B : {NONE, TR})
        {
            for(auto order : {rocsparse_order_column, rocsparse_order_row})
            {
                const auto A = spmat(c.format, c.m, c.n);

                // op(B) is mb x nb and C is mc x nc.
                auto stages = [&](int64_t mb, int64_t nb, int64_t mc, int64_t nc) -> Stages {
                    const auto op_A = c.op_A;
                    const auto B    = op_dnmat(op_B, mb, nb, order);
                    const auto C    = dnmat(mc, nc, order);
                    auto       call = [=](rocsparse_spmm_stage stage, void* temp) {
                        return rocsparse_spmm(handle,
                                              op_A,
                                              op_B,
                                              &alpha,
                                              A,
                                              B,
                                              &beta,
                                              C,
                                              DT,
                                              rocsparse_spmm_alg_default,
                                              stage,
                                              &size,
                                              temp);
                    };
                    return {
                        {"buffer size",
                         [=] { return call(rocsparse_spmm_stage_buffer_size, nullptr); }},
                        {"preprocess",
                         [=] { return call(rocsparse_spmm_stage_preprocess, buffer); }},
                        {"compute", [=] { return call(rocsparse_spmm_stage_compute, buffer); }}};
                };

                const std::string what = "format " + std::to_string(c.format) + ", operation A "
                                         + std::to_string(c.op_A) + ", operation B "
                                         + std::to_string(op_B) + ", order " + std::to_string(order)
                                         + ", rows " + std::to_string(c.m);
                const int64_t m = (c.op_A == NONE) ? c.m : c.n;
                const int64_t k = (c.op_A == NONE) ? c.n : c.m;

                expect_valid(what + ", matching", stages(k, 3, m, 3));
                expect_invalid(what + ", B with too few rows", stages(k - 1, 3, m, 3));
                expect_invalid(what + ", B with too many rows", stages(k + 1, 3, m, 3));
                expect_invalid(what + ", B with too few columns", stages(k, 2, m, 3));
                expect_invalid(what + ", C with too few rows", stages(k, 3, m - 1, 3));
                expect_invalid(what + ", C with too many rows", stages(k, 3, m + 1, 3));
                expect_invalid(what + ", C with too few columns", stages(k, 3, m, 2));
            }
        }
    }
}

// ===========================================================================
// SDDMM: op(A) * op(B) has the shape of C
// ===========================================================================
TEST_F(GenericShapes, sddmm)
{
    for(auto format : {rocsparse_format_coo,
                       rocsparse_format_coo_aos,
                       rocsparse_format_csr,
                       rocsparse_format_csc,
                       rocsparse_format_ell})
    {
        for(auto op_A : {NONE, TR})
        {
            for(auto op_B : {NONE, TR})
            {
                const auto C = spmat(format, 4, 6);

                // op(A) is ma x na and op(B) is mb x nb.
                auto stages = [&](int64_t ma, int64_t na, int64_t mb, int64_t nb) -> Stages {
                    const auto alg = rocsparse_sddmm_alg_default;
                    const auto A   = op_dnmat(op_A, ma, na);
                    const auto B   = op_dnmat(op_B, mb, nb);
                    return {{"buffer size",
                             [=] {
                                 return rocsparse_sddmm_buffer_size(
                                     handle, op_A, op_B, &alpha, A, B, &beta, C, DT, alg, &size);
                             }},
                            {"preprocess",
                             [=] {
                                 return rocsparse_sddmm_preprocess(
                                     handle, op_A, op_B, &alpha, A, B, &beta, C, DT, alg, buffer);
                             }},
                            {"compute", [=] {
                                 return rocsparse_sddmm(
                                     handle, op_A, op_B, &alpha, A, B, &beta, C, DT, alg, buffer);
                             }}};
                };

                const std::string what = "format " + std::to_string(format) + ", operation A "
                                         + std::to_string(op_A) + ", operation B "
                                         + std::to_string(op_B);
                expect_valid(what + ", matching", stages(4, 3, 3, 6));
                expect_invalid(what + ", A with too few rows", stages(3, 3, 3, 6));
                expect_invalid(what + ", A with too few columns", stages(4, 2, 3, 6));
                expect_invalid(what + ", B with too few rows", stages(4, 3, 2, 6));
                expect_invalid(what + ", B with too few columns", stages(4, 3, 3, 5));
                expect_invalid(what + ", B with too many columns", stages(4, 3, 3, 7));
            }
        }
    }
}

// ===========================================================================
// SpGEMM: C = alpha * A * B + beta * D
// ===========================================================================
TEST_F(GenericShapes, spgemm)
{
    // The product is formed if with_alpha is true, and D is added if with_beta is true.
    auto stages = [&](bool                  with_alpha,
                      bool                  with_beta,
                      rocsparse_spmat_descr A,
                      rocsparse_spmat_descr B,
                      rocsparse_spmat_descr D,
                      rocsparse_spmat_descr C) -> Stages {
        const void* a    = with_alpha ? &alpha : nullptr;
        const void* b    = with_beta ? &beta : nullptr;
        auto        call = [=](rocsparse_spgemm_stage stage, void* temp) {
            return rocsparse_spgemm(handle,
                                    NONE,
                                    NONE,
                                    a,
                                    A,
                                    B,
                                    b,
                                    D,
                                    C,
                                    DT,
                                    rocsparse_spgemm_alg_default,
                                    stage,
                                    &size,
                                    temp);
        };
        return {{"buffer size", [=] { return call(rocsparse_spgemm_stage_buffer_size, nullptr); }},
                {"nnz", [=] { return call(rocsparse_spgemm_stage_nnz, buffer); }},
                {"compute", [=] { return call(rocsparse_spgemm_stage_compute, buffer); }}};
    };

    for(auto format : {rocsparse_format_csr, rocsparse_format_bsr})
    {
        const std::string what = "format " + std::to_string(format);
        auto mat = [&](int64_t m, int64_t n, int64_t bd = BD) { return spmat(format, m, n, bd); };
        // D is only read, and its shape is only checked, if it has non-zeros.
        auto mat_D
            = [&](int64_t m, int64_t n, int64_t bd = BD) { return identity(format, m, n, bd); };

        expect_valid(what + ", A * B + D",
                     stages(true, true, mat(4, 8), mat(8, 12), mat(4, 12), mat(4, 12)));
        expect_valid(what + ", A * B with an unused D of another shape",
                     stages(true, false, mat(4, 8), mat(8, 12), mat(0, 0), mat(4, 12)));
        expect_valid(what + ", A * B with an empty D of another shape",
                     stages(true, true, mat(4, 8), mat(8, 12), mat(0, 0), mat(4, 12)));
        expect_valid(what + ", D without a product",
                     stages(false, true, mat(4, 8), mat(4, 12), mat(4, 12), mat(4, 12)));

        expect_invalid(what + ", B with too few rows",
                       stages(true, true, mat(4, 8), mat(4, 12), mat(4, 12), mat(4, 12)));
        expect_invalid(what + ", B with too many columns",
                       stages(true, false, mat(4, 8), mat(8, 16), mat(4, 12), mat(4, 12)));
        expect_invalid(what + ", C with too few rows",
                       stages(true, false, mat(8, 8), mat(8, 12), mat(4, 12), mat(4, 12)));
        expect_invalid(what + ", C with too few columns",
                       stages(true, false, mat(4, 8), mat(8, 12), mat(4, 12), mat(4, 8)));
        expect_invalid(what + ", D with too few rows",
                       stages(true, true, mat(8, 8), mat(8, 12), mat_D(4, 12), mat(8, 12)));
        expect_invalid(what + ", D with too few columns",
                       stages(true, true, mat(4, 8), mat(8, 12), mat_D(4, 8), mat(4, 12)));

        if(format == rocsparse_format_bsr)
        {
            // The same scalar shapes with another block dimension.
            expect_invalid(what + ", block dimension of B",
                           stages(true, true, mat(4, 8), mat(8, 12, 4), mat(4, 12), mat(4, 12)));
            expect_invalid(what + ", block dimension of C",
                           stages(true, true, mat(4, 8), mat(8, 12), mat(4, 12), mat(4, 12, 4)));
            expect_invalid(what + ", block dimension of D",
                           stages(true, true, mat(4, 8), mat(8, 12), mat_D(4, 12, 4), mat(4, 12)));
        }
    }
}

// ===========================================================================
// SpGEAM: A, B and C have the same shape
// ===========================================================================
TEST_F(GenericShapes, spgeam)
{
    std::vector<rocsparse_spgeam_descr> descrs;

    // Without a C, only the analysis can run.
    auto stages = [&](int64_t mb, int64_t nb, bool with_C, int64_t mc, int64_t nc) -> Stages {
        const auto A = spmat(rocsparse_format_csr, 4, 6);
        const auto B = spmat(rocsparse_format_csr, mb, nb);
        const auto C = with_C ? spmat(rocsparse_format_csr, mc, nc) : nullptr;

        rocsparse_spgeam_descr descr = nullptr;
        EXPECT_EQ(rocsparse_create_spgeam_descr(&descr), rocsparse_status_success);
        descrs.push_back(descr);

        const rocsparse_spgeam_alg alg = rocsparse_spgeam_alg_default;
        const rocsparse_operation  op  = NONE;
        auto set = [&](rocsparse_spgeam_input input, const void* data, size_t data_size) {
            EXPECT_EQ(rocsparse_spgeam_set_input(handle, descr, input, data, data_size, nullptr),
                      rocsparse_status_success)
                << "input " << input;
        };
        set(rocsparse_spgeam_input_alg, &alg, sizeof(alg));
        set(rocsparse_spgeam_input_operation_A, &op, sizeof(op));
        set(rocsparse_spgeam_input_operation_B, &op, sizeof(op));
        set(rocsparse_spgeam_input_scalar_datatype, &DT, sizeof(DT));
        set(rocsparse_spgeam_input_compute_datatype, &DT, sizeof(DT));
        set(rocsparse_spgeam_input_scalar_alpha, &alpha, sizeof(&alpha));
        set(rocsparse_spgeam_input_scalar_beta, &beta, sizeof(&beta));

        auto buffer_size = [=](rocsparse_spgeam_stage stage) {
            return rocsparse_spgeam_buffer_size(handle, descr, A, B, C, stage, &size, nullptr);
        };
        auto call = [=](rocsparse_spgeam_stage stage) {
            return rocsparse_spgeam(handle, descr, A, B, C, stage, BUFFER_SIZE, buffer, nullptr);
        };

        Stages s = {
            {"analysis buffer size", [=] { return buffer_size(rocsparse_spgeam_stage_analysis); }},
            {"analysis", [=] { return call(rocsparse_spgeam_stage_analysis); }}};
        if(with_C)
        {
            s.push_back({"compute buffer size",
                         [=] { return buffer_size(rocsparse_spgeam_stage_compute); }});
            s.push_back({"compute", [=] { return call(rocsparse_spgeam_stage_compute); }});
        }
        return s;
    };

    expect_valid("matching", stages(4, 6, true, 4, 6));
    expect_valid("matching without C", stages(4, 6, false, 0, 0));
    expect_invalid("B with too few rows", stages(3, 6, true, 4, 6));
    expect_invalid("B with too few columns", stages(4, 5, true, 4, 6));
    expect_invalid("B with too few rows, without C", stages(3, 6, false, 0, 0));
    expect_invalid("C with too few rows", stages(4, 6, true, 3, 6));
    expect_invalid("C with too few columns", stages(4, 6, true, 4, 5));

    for(auto descr : descrs)
    {
        EXPECT_EQ(rocsparse_destroy_spgeam_descr(descr), rocsparse_status_success);
    }
}

// ===========================================================================
// Conversions keep the shape of the matrix
// ===========================================================================
TEST_F(GenericShapes, dense_conversions)
{
    for(auto format : {rocsparse_format_coo, rocsparse_format_csr, rocsparse_format_csc})
    {
        // The dense matrix is m x n and the sparse matrix is 4 x 6.
        auto stages = [&](int64_t m, int64_t n) -> Stages {
            const auto dense     = dnmat(m, n);
            const auto sparse    = spmat(format, 4, 6);
            auto       to_sparse = [=](size_t* p_size, void* temp) {
                return rocsparse_dense_to_sparse(
                    handle, dense, sparse, rocsparse_dense_to_sparse_alg_default, p_size, temp);
            };
            auto to_dense = [=](void* temp) {
                return rocsparse_sparse_to_dense(
                    handle, sparse, dense, rocsparse_sparse_to_dense_alg_default, &size, temp);
            };
            return {{"dense to sparse, buffer size", [=] { return to_sparse(&size, nullptr); }},
                    {"dense to sparse, nnz", [=] { return to_sparse(nullptr, buffer); }},
                    {"dense to sparse, compute", [=] { return to_sparse(&size, buffer); }},
                    {"sparse to dense, buffer size", [=] { return to_dense(nullptr); }},
                    {"sparse to dense, compute", [=] { return to_dense(buffer); }}};
        };

        const std::string what = "format " + std::to_string(format);
        expect_valid(what + ", matching", stages(4, 6));
        expect_invalid(what + ", dense matrix with too few rows", stages(3, 6));
        expect_invalid(what + ", dense matrix with too few columns", stages(4, 5));
        expect_invalid(what + ", dense matrix with too many rows", stages(5, 6));
    }
}

// A blocked ELL target may have the shape of the dense matrix, or that shape rounded up to whole
// blocks.
TEST_F(GenericShapes, dense_to_blocked_ell)
{
    // The dense matrix is 3 x 5 and the blocked ELL matrix is m x n.
    auto stages = [&](int64_t m, int64_t n) -> Stages {
        const auto dense  = dnmat(3, 5);
        const auto sparse = spmat(rocsparse_format_bell, m, n);
        auto       call   = [=](size_t* p_size, void* temp) {
            return rocsparse_dense_to_sparse(
                handle, dense, sparse, rocsparse_dense_to_sparse_alg_default, p_size, temp);
        };
        return {{"buffer size", [=] { return call(&size, nullptr); }},
                {"analysis", [=] { return call(nullptr, buffer); }},
                {"compute", [=] { return call(&size, buffer); }}};
    };

    expect_valid("exact", stages(3, 5));
    expect_valid("rounded up", stages(4, 6));
    expect_invalid("too few rows", stages(2, 6));
    expect_invalid("too few columns", stages(4, 4));
    expect_invalid("too many rows", stages(5, 6));
    expect_invalid("too many columns", stages(4, 7));
}

TEST_F(GenericShapes, sparse_to_sparse)
{
    std::vector<rocsparse_sparse_to_sparse_descr> descrs;

    auto stages = [&](rocsparse_spmat_descr source, rocsparse_spmat_descr target) -> Stages {
        rocsparse_sparse_to_sparse_descr descr = nullptr;
        EXPECT_EQ(rocsparse_create_sparse_to_sparse_descr(
                      &descr, source, target, rocsparse_sparse_to_sparse_alg_default),
                  rocsparse_status_success);
        descrs.push_back(descr);

        auto buffer_size = [=](rocsparse_sparse_to_sparse_stage stage) {
            return rocsparse_sparse_to_sparse_buffer_size(
                handle, descr, source, target, stage, &size);
        };
        auto call = [=](rocsparse_sparse_to_sparse_stage stage) {
            return rocsparse_sparse_to_sparse(
                handle, descr, source, target, stage, BUFFER_SIZE, buffer);
        };
        return {{"analysis buffer size",
                 [=] { return buffer_size(rocsparse_sparse_to_sparse_stage_analysis); }},
                {"analysis", [=] { return call(rocsparse_sparse_to_sparse_stage_analysis); }},
                {"compute buffer size",
                 [=] { return buffer_size(rocsparse_sparse_to_sparse_stage_compute); }},
                {"compute", [=] { return call(rocsparse_sparse_to_sparse_stage_compute); }}};
    };

    const auto csr = rocsparse_format_csr;
    const auto bsr = rocsparse_format_bsr;

    for(auto format : {rocsparse_format_coo, rocsparse_format_csr, rocsparse_format_csc})
    {
        const std::string what = "CSR to format " + std::to_string(format);
        expect_valid(what + ", matching", stages(spmat(csr, 4, 6), spmat(format, 4, 6)));
        expect_invalid(what + ", too few rows", stages(spmat(csr, 4, 6), spmat(format, 3, 6)));
        expect_invalid(what + ", too few columns", stages(spmat(csr, 4, 6), spmat(format, 4, 5)));
        expect_invalid(what + ", too many rows", stages(spmat(csr, 4, 6), spmat(format, 5, 6)));
    }

    // A BSR target is rounded up to whole blocks.
    expect_valid("CSR to BSR, exact", stages(spmat(csr, 4, 6), spmat(bsr, 4, 6)));
    expect_valid("CSR to BSR, padded", stages(spmat(csr, 3, 5), spmat(bsr, 4, 6)));
    expect_invalid("CSR to BSR, too few rows", stages(spmat(csr, 5, 6), spmat(bsr, 4, 6)));
    expect_invalid("CSR to BSR, too few columns", stages(spmat(csr, 4, 7), spmat(bsr, 4, 6)));
    expect_invalid("CSR to BSR, too many rows", stages(spmat(csr, 4, 6), spmat(bsr, 6, 6)));

    // A BSR source has the scalar size of its blocks.
    expect_valid("BSR to CSR, matching", stages(spmat(bsr, 4, 6), spmat(csr, 4, 6)));
    expect_invalid("BSR to CSR, size in blocks", stages(spmat(bsr, 4, 6), spmat(csr, 2, 3)));

    for(auto descr : descrs)
    {
        EXPECT_EQ(rocsparse_destroy_sparse_to_sparse_descr(descr), rocsparse_status_success);
    }
}

TEST_F(GenericShapes, extract)
{
    std::vector<rocsparse_extract_descr> descrs;

    for(auto format : {rocsparse_format_csr, rocsparse_format_csc})
    {
        auto stages = [&](int64_t m, int64_t n) -> Stages {
            const auto source = spmat(format, 4, 6);
            const auto target = spmat(format, m, n);

            rocsparse_extract_descr descr = nullptr;
            EXPECT_EQ(rocsparse_create_extract_descr(
                          &descr, source, target, rocsparse_extract_alg_default),
                      rocsparse_status_success);
            descrs.push_back(descr);

            auto buffer_size = [=](rocsparse_extract_stage stage) {
                return rocsparse_extract_buffer_size(handle, descr, source, target, stage, &size);
            };
            auto call = [=](rocsparse_extract_stage stage) {
                return rocsparse_extract(handle, descr, source, target, stage, BUFFER_SIZE, buffer);
            };
            return {{"analysis buffer size",
                     [=] { return buffer_size(rocsparse_extract_stage_analysis); }},
                    {"analysis", [=] { return call(rocsparse_extract_stage_analysis); }},
                    {"compute buffer size",
                     [=] { return buffer_size(rocsparse_extract_stage_compute); }},
                    {"compute", [=] { return call(rocsparse_extract_stage_compute); }}};
        };

        const std::string what = "format " + std::to_string(format);
        expect_valid(what + ", matching", stages(4, 6));
        expect_invalid(what + ", too few rows", stages(3, 6));
        expect_invalid(what + ", too few columns", stages(4, 5));
        expect_invalid(what + ", too many rows", stages(5, 6));
    }

    for(auto descr : descrs)
    {
        EXPECT_EQ(rocsparse_destroy_extract_descr(descr), rocsparse_status_success);
    }
}

// ===========================================================================
// Incomplete factorizations: A is square
// ===========================================================================
#define GENERIC_SHAPES_FACTORIZATION(NAME, ...)                                                    \
    TEST_F(GenericShapes, NAME)                                                                    \
    {                                                                                              \
        std::vector<rocsparse_##NAME##_descr> descrs;                                              \
        auto stages = [&](rocsparse_format format, int64_t m, int64_t n) -> Stages {               \
            const auto               A     = identity(format, m, n);                               \
            rocsparse_##NAME##_descr descr = nullptr;                                              \
            EXPECT_EQ(rocsparse_##NAME##_descr_create(handle, &descr, nullptr),                    \
                      rocsparse_status_success);                                                   \
            descrs.push_back(descr);                                                               \
                                                                                                   \
            const rocsparse_##NAME##_alg    alg    = rocsparse_##NAME##_alg_default;               \
            const rocsparse_analysis_policy policy = rocsparse_analysis_policy_force;              \
            auto set = [&](rocsparse_##NAME##_input input, const void* data, size_t data_size) {   \
                EXPECT_EQ(                                                                         \
                    rocsparse_##NAME##_set_input(handle, descr, input, data, data_size, nullptr),  \
                    rocsparse_status_success)                                                      \
                    << "input " << input;                                                          \
            };                                                                                     \
            set(rocsparse_##NAME##_input_alg, &alg, sizeof(alg));                                  \
            set(rocsparse_##NAME##_input_analysis_policy, &policy, sizeof(policy));                \
            set(rocsparse_##NAME##_input_compute_datatype, &DT, sizeof(DT));                       \
                                                                                                   \
            auto buffer_size = [=](rocsparse_##NAME##_stage stage) {                               \
                return rocsparse_##NAME##_buffer_size(handle, descr, A, A, stage, &size, nullptr); \
            };                                                                                     \
            auto call = [=](rocsparse_##NAME##_stage stage) {                                      \
                return rocsparse_##NAME(handle, descr, A, A, stage, BUFFER_SIZE, buffer, nullptr); \
            };                                                                                     \
            return {{"analysis buffer size",                                                       \
                     [=] { return buffer_size(rocsparse_##NAME##_stage_analysis); }},              \
                    {"analysis", [=] { return call(rocsparse_##NAME##_stage_analysis); }},         \
                    {"compute buffer size",                                                        \
                     [=] { return buffer_size(rocsparse_##NAME##_stage_compute); }},               \
                    {"compute", [=] { return call(rocsparse_##NAME##_stage_compute); }}};          \
        };                                                                                         \
                                                                                                   \
        for(auto format : {__VA_ARGS__})                                                           \
        {                                                                                          \
            const std::string what = "format " + std::to_string(format);                           \
            expect_valid(what + ", square", stages(format, 4, 4));                                 \
            expect_invalid(what + ", too many columns", stages(format, 4, 6));                     \
        }                                                                                          \
                                                                                                   \
        for(auto descr : descrs)                                                                   \
        {                                                                                          \
            EXPECT_EQ(rocsparse_##NAME##_descr_destroy(handle, descr, nullptr),                    \
                      rocsparse_status_success);                                                   \
        }                                                                                          \
    }

GENERIC_SHAPES_FACTORIZATION(spic0, rocsparse_format_csr, rocsparse_format_bsr)
GENERIC_SHAPES_FACTORIZATION(spilu0, rocsparse_format_csr, rocsparse_format_bsr)
GENERIC_SHAPES_FACTORIZATION(spildlt0, rocsparse_format_csr)

#undef GENERIC_SHAPES_FACTORIZATION
