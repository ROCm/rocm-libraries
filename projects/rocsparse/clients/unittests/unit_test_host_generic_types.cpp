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
// Type validation of the generic routines. Data and index types that are valid by themselves,
// but whose combination has no kernel, must return rocsparse_status_not_implemented in every
// stage, not only in the compute stage.
//
// Each test first runs all stages with supported types, which must succeed.
//
#include "unit_test_utils.hpp"

#include <functional>
#include <string>
#include <utility>
#include <vector>

using namespace rocsparse_ut;

namespace
{
    constexpr rocsparse_indextype  I32  = rocsparse_indextype_i32;
    constexpr rocsparse_indextype  I64  = rocsparse_indextype_i64;
    constexpr rocsparse_datatype   F32  = rocsparse_datatype_f32_r;
    constexpr rocsparse_datatype   F64  = rocsparse_datatype_f64_r;
    constexpr rocsparse_index_base BASE = rocsparse_index_base_zero;
    constexpr rocsparse_operation  NONE = rocsparse_operation_none;
    constexpr rocsparse_direction  DIR  = rocsparse_direction_row;

    // Every matrix is N x N. The BSR and blocked ELL matrices have blocks of size BD.
    constexpr int64_t N  = 4;
    constexpr int64_t BD = 2;

    // Large enough for every array and data type used here.
    constexpr size_t NUM_BYTES = 1 << 16;

    // The calls of one routine, one per stage, in the order in which they have to run.
    using Stages = std::vector<std::pair<std::string, std::function<rocsparse_status()>>>;

    void expect_stages(const std::string& what, const Stages& stages, rocsparse_status expected)
    {
        for(const auto& stage : stages)
        {
            EXPECT_EQ(stage.second(), expected) << what << ", stage " << stage.first;
        }
    }

    // The types of the two inputs, of the output, and of the computation.
    struct Types
    {
        const char*        name;
        rocsparse_datatype a;
        rocsparse_datatype x;
        rocsparse_datatype y;
        rocsparse_datatype compute;
    };

    constexpr Types SUPPORTED = {"f32", F32, F32, F32, F32};

    const std::vector<Types> UNSUPPORTED
        = {{"first input f64", F64, F32, F32, F32},
           {"second input f64", F32, F64, F32, F32},
           {"output f64", F32, F32, F64, F32},
           {"compute type f64", F32, F32, F32, F64},
           {"compute type i32", F32, F32, F32, rocsparse_datatype_i32_r},
           {"inputs i8, output f64", rocsparse_datatype_i8_r, rocsparse_datatype_i8_r, F64, F64}};
}

class GenericTypes : public HandleTest
{
protected:
    device_vector<int32_t> ptr{std::vector<int32_t>{0, 1, 2, 3, 4}};
    device_vector<int32_t> ind{std::vector<int32_t>{0, 1, 2, 3}};
    device_vector<int32_t> aos_ind{std::vector<int32_t>{0, 0, 1, 1, 2, 2, 3, 3}};
    device_vector<int32_t> sell_offsets{std::vector<int32_t>{0, 2, 4}};
    device_vector<char>    val{std::vector<char>(NUM_BYTES, 0)};
    device_vector<char>    buffer{NUM_BYTES};

    // Wide enough for the scalar of any compute type.
    double alpha[2] = {0.0, 0.0};
    double beta[2]  = {0.0, 0.0};
    size_t size     = 0;

    std::vector<rocsparse_spmat_descr> spmats;
    std::vector<rocsparse_dnmat_descr> dnmats;
    std::vector<rocsparse_dnvec_descr> dnvecs;
    std::vector<rocsparse_spvec_descr> spvecs;
    std::vector<rocsparse_spmv_descr>  spmv_descrs;

    void SetUp() override
    {
        HandleTest::SetUp();
        ASSERT_TRUE(ptr.ptr && ind.ptr && aos_ind.ptr && sell_offsets.ptr && val.ptr && buffer.ptr);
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
        for(auto d : spmv_descrs)
        {
            EXPECT_EQ(rocsparse_destroy_spmv_descr(d), rocsparse_status_success);
        }
        HandleTest::TearDown();
    }

    // A diagonal matrix. The offsets and the indices have the given types, and the formats with
    // a single index type use ind_type. The arrays hold 32-bit indices, so a matrix with a
    // 64-bit index type must not reach a kernel.
    rocsparse_spmat_descr spmat(rocsparse_format    format,
                                rocsparse_datatype  type,
                                rocsparse_indextype ptr_type = I32,
                                rocsparse_indextype ind_type = I32)
    {
        rocsparse_spmat_descr d      = nullptr;
        rocsparse_status      status = rocsparse_status_not_implemented;
        switch(format)
        {
        case rocsparse_format_coo:
            status = rocsparse_create_coo_descr(&d, N, N, N, ind, ind, val, ind_type, BASE, type);
            break;
        case rocsparse_format_coo_aos:
            status
                = rocsparse_create_coo_aos_descr(&d, N, N, N, aos_ind, val, ind_type, BASE, type);
            break;
        case rocsparse_format_csr:
            status = rocsparse_create_csr_descr(
                &d, N, N, N, ptr, ind, val, ptr_type, ind_type, BASE, type);
            break;
        case rocsparse_format_csc:
            status = rocsparse_create_csc_descr(
                &d, N, N, N, ptr, ind, val, ptr_type, ind_type, BASE, type);
            break;
        case rocsparse_format_ell:
            status = rocsparse_create_ell_descr(&d, N, N, ind, val, 1, ind_type, BASE, type);
            break;
        case rocsparse_format_bell:
            status = rocsparse_create_bell_descr(
                &d, N, N, DIR, BD, BD, ind, val, ind_type, BASE, type);
            break;
        case rocsparse_format_bsr:
            status = rocsparse_create_bsr_descr(
                &d, N / BD, N / BD, N / BD, DIR, BD, ptr, ind, val, ptr_type, ind_type, BASE, type);
            break;
        case rocsparse_format_sell:
            status = rocsparse_create_sell_descr(
                &d, N, N, N, 2, N, sell_offsets, ind, val, ptr_type, ind_type, BASE, type);
            break;
        }
        EXPECT_EQ(status, rocsparse_status_success) << "format " << format;
        spmats.push_back(d);
        return d;
    }

    rocsparse_dnmat_descr dnmat(rocsparse_datatype type)
    {
        rocsparse_dnmat_descr d = nullptr;
        EXPECT_EQ(rocsparse_create_dnmat_descr(&d, N, N, N, val, type, rocsparse_order_column),
                  rocsparse_status_success);
        dnmats.push_back(d);
        return d;
    }

    rocsparse_dnvec_descr dnvec(rocsparse_datatype type)
    {
        rocsparse_dnvec_descr d = nullptr;
        EXPECT_EQ(rocsparse_create_dnvec_descr(&d, N, val, type), rocsparse_status_success);
        dnvecs.push_back(d);
        return d;
    }

    rocsparse_spvec_descr spvec(rocsparse_datatype type)
    {
        rocsparse_spvec_descr d = nullptr;
        EXPECT_EQ(rocsparse_create_spvec_descr(&d, N, N, ind, val, I32, BASE, type),
                  rocsparse_status_success);
        spvecs.push_back(d);
        return d;
    }

    rocsparse_spmv_descr spmv_descr(rocsparse_datatype compute,
                                    rocsparse_spmv_alg alg = rocsparse_spmv_alg_default)
    {
        rocsparse_spmv_descr d = nullptr;
        EXPECT_EQ(rocsparse_create_spmv_descr(&d), rocsparse_status_success);
        spmv_descrs.push_back(d);

        auto set = [&](rocsparse_spmv_input input, const void* data, size_t data_size) {
            EXPECT_EQ(rocsparse_spmv_set_input(handle, d, input, data, data_size, nullptr),
                      rocsparse_status_success)
                << "input " << input;
        };
        set(rocsparse_spmv_input_alg, &alg, sizeof(alg));
        set(rocsparse_spmv_input_operation, &NONE, sizeof(NONE));
        set(rocsparse_spmv_input_scalar_datatype, &compute, sizeof(compute));
        set(rocsparse_spmv_input_compute_datatype, &compute, sizeof(compute));
        return d;
    }

    Stages spmv(rocsparse_spmat_descr A, const Types& t)
    {
        const auto x    = dnvec(t.x);
        const auto y    = dnvec(t.y);
        const auto type = t.compute;
        auto       call = [=](rocsparse_spmv_stage stage, void* temp) {
            return rocsparse_spmv(handle,
                                  NONE,
                                  alpha,
                                  A,
                                  x,
                                  beta,
                                  y,
                                  type,
                                  rocsparse_spmv_alg_default,
                                  stage,
                                  &size,
                                  temp);
        };
        return {{"buffer size", [=] { return call(rocsparse_spmv_stage_buffer_size, nullptr); }},
                {"preprocess", [=] { return call(rocsparse_spmv_stage_preprocess, buffer); }},
                {"compute", [=] { return call(rocsparse_spmv_stage_compute, buffer); }}};
    }

    rocsparse_status v2_spmv(rocsparse_spmv_descr    descr,
                             rocsparse_spmat_descr   A,
                             rocsparse_dnvec_descr   x,
                             rocsparse_dnvec_descr   y,
                             rocsparse_v2_spmv_stage stage)
    {
        return rocsparse_v2_spmv(
            handle, descr, alpha, A, x, beta, y, stage, NUM_BYTES, buffer, nullptr);
    }

    // The stages that can run without a successful analysis.
    Stages v2_spmv_first_stages(rocsparse_spmv_descr  descr,
                                rocsparse_spmat_descr A,
                                rocsparse_dnvec_descr x,
                                rocsparse_dnvec_descr y)
    {
        auto buffer_size = [=](rocsparse_v2_spmv_stage stage) {
            return rocsparse_v2_spmv_buffer_size(handle, descr, A, x, y, stage, &size, nullptr);
        };
        return {
            {"analysis buffer size", [=] { return buffer_size(rocsparse_v2_spmv_stage_analysis); }},
            {"compute buffer size", [=] { return buffer_size(rocsparse_v2_spmv_stage_compute); }},
            {"analysis",
             [=] { return v2_spmv(descr, A, x, y, rocsparse_v2_spmv_stage_analysis); }}};
    }

    Stages spmm(rocsparse_spmat_descr A, const Types& t)
    {
        const auto B    = dnmat(t.x);
        const auto C    = dnmat(t.y);
        const auto type = t.compute;
        auto       call = [=](rocsparse_spmm_stage stage, void* temp) {
            return rocsparse_spmm(handle,
                                  NONE,
                                  NONE,
                                  alpha,
                                  A,
                                  B,
                                  beta,
                                  C,
                                  type,
                                  rocsparse_spmm_alg_default,
                                  stage,
                                  &size,
                                  temp);
        };
        return {{"buffer size", [=] { return call(rocsparse_spmm_stage_buffer_size, nullptr); }},
                {"preprocess", [=] { return call(rocsparse_spmm_stage_preprocess, buffer); }},
                {"compute", [=] { return call(rocsparse_spmm_stage_compute, buffer); }}};
    }

    Stages sddmm(rocsparse_spmat_descr C, const Types& t)
    {
        const auto A    = dnmat(t.a);
        const auto B    = dnmat(t.x);
        const auto type = t.compute;
        const auto alg  = rocsparse_sddmm_alg_default;
        return {{"buffer size",
                 [=] {
                     return rocsparse_sddmm_buffer_size(
                         handle, NONE, NONE, alpha, A, B, beta, C, type, alg, &size);
                 }},
                {"preprocess",
                 [=] {
                     return rocsparse_sddmm_preprocess(
                         handle, NONE, NONE, alpha, A, B, beta, C, type, alg, buffer);
                 }},
                {"compute", [=] {
                     return rocsparse_sddmm(
                         handle, NONE, NONE, alpha, A, B, beta, C, type, alg, buffer);
                 }}};
    }

    Stages dense_to_sparse(rocsparse_dnmat_descr A, rocsparse_spmat_descr B)
    {
        auto call = [=](size_t* buffer_size, void* temp) {
            return rocsparse_dense_to_sparse(
                handle, A, B, rocsparse_dense_to_sparse_alg_default, buffer_size, temp);
        };
        return {{"buffer size", [=] { return call(&size, nullptr); }},
                {"analysis", [=] { return call(nullptr, buffer); }},
                {"compute", [=] { return call(&size, buffer); }}};
    }

    Stages sparse_to_dense(rocsparse_spmat_descr A, rocsparse_dnmat_descr B)
    {
        auto call = [=](size_t* buffer_size, void* temp) {
            return rocsparse_sparse_to_dense(
                handle, A, B, rocsparse_sparse_to_dense_alg_default, buffer_size, temp);
        };
        return {{"buffer size", [=] { return call(&size, nullptr); }},
                {"compute", [=] { return call(nullptr, buffer); }}};
    }
};

TEST_F(GenericTypes, spvv)
{
    double result[2] = {};
    auto   stages    = [&](const Types& t) -> Stages {
        const auto x    = spvec(t.a);
        const auto y    = dnvec(t.x);
        const auto type = t.compute;
        return {{"buffer size",
                 [=, &result] {
                     return rocsparse_spvv(handle, NONE, x, y, result, type, &size, nullptr);
                 }},
                {"compute", [=, &result] {
                     return rocsparse_spvv(handle, NONE, x, y, result, type, &size, buffer);
                 }}};
    };

    expect_stages("f32", stages(SUPPORTED), rocsparse_status_success);
    for(const auto& t : UNSUPPORTED)
    {
        // The result has the compute type.
        if(t.y == t.compute)
        {
            expect_stages(t.name, stages(t), rocsparse_status_not_implemented);
        }
    }
    expect_stages(
        "compute type f64", stages({"", F32, F32, F64, F64}), rocsparse_status_not_implemented);
}

TEST_F(GenericTypes, spmv)
{
    for(auto format : {rocsparse_format_coo,
                       rocsparse_format_coo_aos,
                       rocsparse_format_csr,
                       rocsparse_format_csc,
                       rocsparse_format_ell,
                       rocsparse_format_bsr})
    {
        const std::string what = "format " + std::to_string(format) + ", ";

        expect_stages(what + "f32", spmv(spmat(format, F32), SUPPORTED), rocsparse_status_success);
        for(const auto& t : UNSUPPORTED)
        {
            expect_stages(
                what + t.name, spmv(spmat(format, t.a), t), rocsparse_status_not_implemented);
        }
    }

    for(auto format : {rocsparse_format_csr, rocsparse_format_csc, rocsparse_format_bsr})
    {
        expect_stages("format " + std::to_string(format) + ", i32 offsets and i64 indices",
                      spmv(spmat(format, F32, I32, I64), SUPPORTED),
                      rocsparse_status_not_implemented);
    }
}

TEST_F(GenericTypes, v2_spmv)
{
    constexpr auto compute = rocsparse_v2_spmv_stage_compute;

    for(auto format : {rocsparse_format_coo,
                       rocsparse_format_coo_aos,
                       rocsparse_format_csr,
                       rocsparse_format_csc,
                       rocsparse_format_ell,
                       rocsparse_format_bsr,
                       rocsparse_format_sell})
    {
        const std::string what = "format " + std::to_string(format) + ", ";

        const auto descr = spmv_descr(F32);
        const auto A     = spmat(format, F32);
        const auto f32   = dnvec(F32);
        const auto f64   = dnvec(F64);
        expect_stages(
            what + "f32", v2_spmv_first_stages(descr, A, f32, f32), rocsparse_status_success);
        EXPECT_EQ(v2_spmv(descr, A, f32, f32, compute), rocsparse_status_success) << what;

        // The compute stage can get other vectors than the analysis.
        EXPECT_EQ(v2_spmv(descr, A, f64, f32, compute), rocsparse_status_not_implemented) << what;
        EXPECT_EQ(v2_spmv(descr, A, f32, f64, compute), rocsparse_status_not_implemented) << what;

        for(const auto& t : UNSUPPORTED)
        {
            expect_stages(what + t.name,
                          v2_spmv_first_stages(
                              spmv_descr(t.compute), spmat(format, t.a), dnvec(t.x), dnvec(t.y)),
                          rocsparse_status_not_implemented);
        }
    }

    for(auto format :
        {rocsparse_format_csr, rocsparse_format_csc, rocsparse_format_bsr, rocsparse_format_sell})
    {
        expect_stages("format " + std::to_string(format) + ", i32 offsets and i64 indices",
                      v2_spmv_first_stages(
                          spmv_descr(F32), spmat(format, F32, I32, I64), dnvec(F32), dnvec(F32)),
                      rocsparse_status_not_implemented);
    }
}

// An algorithm of another format is an invalid value, in the buffer size as well.
TEST_F(GenericTypes, v2_spmv_algorithm_of_another_format)
{
    for(auto alg : {rocsparse_spmv_alg_coo,
                    rocsparse_spmv_alg_coo_atomic,
                    rocsparse_spmv_alg_ell,
                    rocsparse_spmv_alg_bsr,
                    rocsparse_spmv_alg_sell})
    {
        expect_stages(
            "CSR, algorithm " + std::to_string(alg),
            v2_spmv_first_stages(
                spmv_descr(F32, alg), spmat(rocsparse_format_csr, F32), dnvec(F32), dnvec(F32)),
            rocsparse_status_invalid_value);
    }
}

TEST_F(GenericTypes, spmm)
{
    for(auto format : {rocsparse_format_coo,
                       rocsparse_format_csr,
                       rocsparse_format_csc,
                       rocsparse_format_bell,
                       rocsparse_format_bsr})
    {
        const std::string what = "format " + std::to_string(format) + ", ";

        expect_stages(what + "f32", spmm(spmat(format, F32), SUPPORTED), rocsparse_status_success);
        for(const auto& t : UNSUPPORTED)
        {
            expect_stages(
                what + t.name, spmm(spmat(format, t.a), t), rocsparse_status_not_implemented);
        }
    }

    for(auto format : {rocsparse_format_csr, rocsparse_format_csc, rocsparse_format_bsr})
    {
        expect_stages("format " + std::to_string(format) + ", i32 offsets and i64 indices",
                      spmm(spmat(format, F32, I32, I64), SUPPORTED),
                      rocsparse_status_not_implemented);
    }
}

TEST_F(GenericTypes, sddmm)
{
    for(auto format : {rocsparse_format_coo,
                       rocsparse_format_coo_aos,
                       rocsparse_format_csr,
                       rocsparse_format_csc,
                       rocsparse_format_ell})
    {
        const std::string what = "format " + std::to_string(format) + ", ";

        expect_stages(what + "f32", sddmm(spmat(format, F32), SUPPORTED), rocsparse_status_success);
        for(const auto& t : UNSUPPORTED)
        {
            expect_stages(
                what + t.name, sddmm(spmat(format, t.y), t), rocsparse_status_not_implemented);
        }
    }

    for(auto format : {rocsparse_format_csr, rocsparse_format_csc})
    {
        expect_stages("format " + std::to_string(format) + ", i32 offsets and i64 indices",
                      sddmm(spmat(format, F32, I32, I64), SUPPORTED),
                      rocsparse_status_not_implemented);
    }
}

TEST_F(GenericTypes, sddmm_empty_pattern)
{
    rocsparse_spmat_descr C = nullptr;
    ASSERT_EQ(rocsparse_create_coo_descr(&C, N, N, 0, nullptr, nullptr, nullptr, I32, BASE, F32),
              rocsparse_status_success);
    spmats.push_back(C);

    expect_stages("f32", sddmm(C, SUPPORTED), rocsparse_status_success);
    constexpr Types unsupported = {"compute type f64", F32, F32, F32, F64};
    expect_stages(unsupported.name, sddmm(C, unsupported), rocsparse_status_not_implemented);
}

TEST_F(GenericTypes, dense_to_sparse)
{
    for(auto format :
        {rocsparse_format_coo, rocsparse_format_csr, rocsparse_format_csc, rocsparse_format_bell})
    {
        const std::string what = "format " + std::to_string(format) + ", ";

        expect_stages(what + "f64 to f32",
                      dense_to_sparse(dnmat(F64), spmat(format, F32)),
                      rocsparse_status_not_implemented);
        expect_stages(what + "f32 to f64",
                      dense_to_sparse(dnmat(F32), spmat(format, F64)),
                      rocsparse_status_not_implemented);
        // This overwrites the shared index arrays.
        expect_stages(what + "f32",
                      dense_to_sparse(dnmat(F32), spmat(format, F32)),
                      rocsparse_status_success);
    }

    for(auto format : {rocsparse_format_csr, rocsparse_format_csc})
    {
        expect_stages("format " + std::to_string(format) + ", i32 offsets and i64 indices",
                      dense_to_sparse(dnmat(F32), spmat(format, F32, I32, I64)),
                      rocsparse_status_not_implemented);
    }
}

TEST_F(GenericTypes, sparse_to_dense)
{
    for(auto format : {rocsparse_format_coo, rocsparse_format_csr, rocsparse_format_csc})
    {
        const std::string what = "format " + std::to_string(format) + ", ";

        expect_stages(what + "f32",
                      sparse_to_dense(spmat(format, F32), dnmat(F32)),
                      rocsparse_status_success);
        expect_stages(what + "f64 to f32",
                      sparse_to_dense(spmat(format, F64), dnmat(F32)),
                      rocsparse_status_not_implemented);
        expect_stages(what + "f32 to f64",
                      sparse_to_dense(spmat(format, F32), dnmat(F64)),
                      rocsparse_status_not_implemented);
    }

    for(auto format : {rocsparse_format_csr, rocsparse_format_csc})
    {
        expect_stages("format " + std::to_string(format) + ", i32 offsets and i64 indices",
                      sparse_to_dense(spmat(format, F32, I32, I64), dnmat(F32)),
                      rocsparse_status_not_implemented);
    }
}
