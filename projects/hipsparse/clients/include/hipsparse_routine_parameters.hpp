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

#pragma once

#include "hipsparse_arguments.hpp"
#include <initializer_list>
#include <string_view>
#include <variant>

namespace hipsparse_parameters
{
    // The CLI uses the canonical long option; the table and sweep use the label.
    // Test names use the raw values in declaration order, including imaginary parts.
    using value = std::variant<int, double, bool, const char*>;
    struct parameter
    {
        std::string_view option;
        const char*      label;
        value (*get)(const Arguments&);
    };

    template <auto Member, auto Format = nullptr>
    constexpr parameter field(const char* option, const char* label)
    {
        return {option, label, [](const Arguments& arg) -> value {
                    if constexpr(Format == nullptr)
                        return arg.*Member;
                    else
                        return Format(arg.*Member);
                }};
    }

    using list = std::initializer_list<parameter>;
    struct routine
    {
        list types;
        list fields;
    };

    // Input-only options are represented by the resolved types or matrix dimensions.
    inline constexpr parameter precision{"precision", nullptr, nullptr};
    inline constexpr parameter indextype{"indextype", nullptr, nullptr};
    inline constexpr parameter file{"file", nullptr, nullptr};

    // clang-format off
    inline constexpr auto I = field<&Arguments::index_type_I, hipsparse_indextype2string>("index_type_I", "itype");
    inline constexpr auto J = field<&Arguments::index_type_J, hipsparse_indextype2string>("index_type_J", "jtype");
    inline constexpr auto A = field<&Arguments::a_type, hipsparse_datatype2string>("a_type", "a_type");
    inline constexpr auto B = field<&Arguments::b_type, hipsparse_datatype2string>("b_type", "b_type");
    inline constexpr auto C = field<&Arguments::c_type, hipsparse_datatype2string>("c_type", "c_type");
    inline constexpr auto X = field<&Arguments::x_type, hipsparse_datatype2string>("x_type", "x_type");
    inline constexpr auto Y = field<&Arguments::y_type, hipsparse_datatype2string>("y_type", "y_type");
    inline constexpr auto T = field<&Arguments::compute_type, hipsparse_datatype2string>("compute_type", "compute_type");

    // The legacy dispatcher also checks the index preset (only 's' is valid).
    inline constexpr list t      = {precision, indextype, T};
    inline constexpr list it     = {precision, indextype, I, T};
    inline constexpr list ijt    = {precision, indextype, I, J, T};
    inline constexpr list iaxyt  = {precision, indextype, I, A, X, Y, T};
    inline constexpr list ijaxyt = {precision, indextype, I, J, A, X, Y, T};
    inline constexpr list iabct  = {precision, indextype, I, A, B, C, T};
    inline constexpr list ijabct = {precision, indextype, I, J, A, B, C, T};

    inline constexpr auto M = field<&Arguments::M>("sizem", "M");
    inline constexpr auto N = field<&Arguments::N>("sizen", "N");
    inline constexpr auto K = field<&Arguments::K>("sizek", "K");
    inline constexpr auto nnz = field<&Arguments::nnz>("sizennz", "nnz");
    inline constexpr auto block_dim = field<&Arguments::block_dim>("blockdim", "block_dim");
    inline constexpr auto row_block_dimA = field<&Arguments::row_block_dimA>("row-blockdimA", "row_block_dimA");
    inline constexpr auto col_block_dimA = field<&Arguments::col_block_dimA>("col-blockdimA", "col_block_dimA");
    inline constexpr auto row_block_dimB = field<&Arguments::row_block_dimB>("row-blockdimB", "row_block_dimB");
    inline constexpr auto col_block_dimB = field<&Arguments::col_block_dimB>("col-blockdimB", "col_block_dimB");
    inline constexpr auto ld_multiplier_A = field<&Arguments::ld_multiplier_A>("ld_multiplier_A", "ld_multiplier_A");
    inline constexpr auto ld_multiplier_B = field<&Arguments::ld_multiplier_B>("ld_multiplier_B", "ld_multiplier_B");
    inline constexpr auto ld_multiplier_C = field<&Arguments::ld_multiplier_C>("ld_multiplier_C", "ld_multiplier_C");
    inline constexpr auto batch_count = field<&Arguments::batch_count>("batch_count", "batch_count");
    inline constexpr auto alpha = field<&Arguments::alpha>("alpha", "alpha");
    inline constexpr auto alphai = field<&Arguments::alphai>("alphai", nullptr);
    inline constexpr auto beta = field<&Arguments::beta>("beta", "beta");
    inline constexpr auto betai = field<&Arguments::betai>("betai", nullptr);
    inline constexpr auto tol = field<&Arguments::tol>("tol", "tol");
    inline constexpr auto toli = field<&Arguments::toli>("toli", nullptr);
    inline constexpr auto c = field<&Arguments::c>("c", "c");
    inline constexpr auto s = field<&Arguments::s>("s", "s");
    inline constexpr auto transA = field<&Arguments::transA, hipsparse_operation2string>("transposeA", "transA");
    inline constexpr auto transB = field<&Arguments::transB, hipsparse_operation2string>("transposeB", "transB");
    inline constexpr auto baseA = field<&Arguments::baseA, hipsparse_indexbase2string>("indexbaseA", "baseA");
    inline constexpr auto baseB = field<&Arguments::baseB, hipsparse_indexbase2string>("indexbaseB", "baseB");
    inline constexpr auto baseC = field<&Arguments::baseC, hipsparse_indexbase2string>("indexbaseC", "baseC");
    inline constexpr auto action = field<&Arguments::action, hipsparse_action2string>("action", "action");
    inline constexpr auto part = field<&Arguments::part, hipsparse_partition2string>("hybpart", "partition");
    inline constexpr auto diag = field<&Arguments::diag_type, hipsparse_diagtype2string>("diag", "diag");
    inline constexpr auto uplo = field<&Arguments::fill_mode, hipsparse_fillmode2string>("uplo", "uplo");
    inline constexpr auto policy = field<&Arguments::solve_policy, hipsparse_solvepolicy2string>("solve_policy", "solve_policy");
    inline constexpr auto dirA = field<&Arguments::dirA, hipsparse_direction2string>("dirA", "dirA");
    inline constexpr auto orderA = field<&Arguments::orderA, hipsparse_order2string>("orderA", "orderA");
    inline constexpr auto orderB = field<&Arguments::orderB, hipsparse_order2string>("orderB", "orderB");
    inline constexpr auto orderC = field<&Arguments::orderC, hipsparse_order2string>("orderC", "orderC");
    inline constexpr auto dense2sparse = field<&Arguments::dense2sparse_alg, hipsparse_densetosparsealg2string>("dense2sparse_alg", "algorithm");
    inline constexpr auto sparse2dense = field<&Arguments::sparse2dense_alg, hipsparse_sparsetodensealg2string>("sparse2dense_alg", "algorithm");
    inline constexpr auto sddmm_alg = field<&Arguments::sddmm_alg, hipsparse_sddmmalg2string>("sddmm_alg", "algorithm");
    inline constexpr auto spmm_alg = field<&Arguments::spmm_alg, hipsparse_spmmalg2string>("spmm_alg", "algorithm");
    inline constexpr auto spmv_alg = field<&Arguments::spmv_alg, hipsparse_spmvalg2string>("spmv_alg", "algorithm");
    inline constexpr auto spsm_alg = field<&Arguments::spsm_alg, hipsparse_spsmalg2string>("spsm_alg", "algorithm");
    inline constexpr auto spsv_alg = field<&Arguments::spsv_alg, hipsparse_spsvalg2string>("spsv_alg", "algorithm");
    inline constexpr auto numericboost = field<&Arguments::numericboost>("numericboost", "numericboost");
    inline constexpr auto boosttol = field<&Arguments::boosttol>("boosttol", "boosttol");
    inline constexpr auto boostval = field<&Arguments::boostval>("boostval", "boostval");
    inline constexpr auto boostvali = field<&Arguments::boostvali>("boostvali", nullptr);
    inline constexpr auto slice_size = field<&Arguments::slice_size>("slice_size", "slice_size");
    inline constexpr auto ell_width = field<&Arguments::ell_width>("ell_width", "ell_width");
    inline constexpr auto gtsv_alg = field<&Arguments::gtsv_alg>("gtsv_alg", "algorithm");
    inline constexpr auto gpsv_alg = field<&Arguments::gpsv_alg>("gpsv_alg", "algorithm");
    inline constexpr auto graph = field<&Arguments::graph_test>("graph_test", "graph_test");
    inline constexpr auto preprocess = field<&Arguments::call_preprocess>("call_preprocess", "call_preprocess");

    // Level 1
    inline constexpr routine axpyi{t, {N, nnz, alpha, alphai, baseA, graph}};
    inline constexpr routine doti{t, {N, nnz, baseA}};
    inline constexpr routine dotci = doti;
    inline constexpr routine gthr{t, {N, nnz, baseA, graph}};
    inline constexpr routine gthrz = gthr;
    inline constexpr routine roti{t, {N, nnz, c, s, baseA, graph}};
    inline constexpr routine sctr = gthr;

    // Level 2
    inline constexpr routine bsrsv2{t, {M, block_dim, alpha, alphai, diag, uplo, policy, transA, dirA, baseA, graph, file}};
    inline constexpr list spmv = {M, N, alpha, alphai, beta, betai, transA, baseA, spmv_alg, preprocess, file};
    inline constexpr routine coomv{iaxyt, spmv};
    inline constexpr routine csrmv{ijaxyt, spmv};
    inline constexpr routine sellmv{ijaxyt, {M, N, slice_size, alpha, alphai, beta, betai, transA, baseA, spmv_alg, preprocess, file}};
    inline constexpr routine csrsv{ijt, {M, N, alpha, alphai, transA, diag, uplo, baseA, spsv_alg, file}};
    inline constexpr routine cscsv = csrsv;
    inline constexpr routine gemvi{t, {M, N, nnz, alpha, alphai, beta, betai, transA, baseA, graph}};
    inline constexpr routine hybmv{t, {M, N, transA, ell_width, alpha, alphai, beta, betai, part, baseA, graph, file}};

    // Level 3
    inline constexpr routine bsrmm{t, {M, N, K, block_dim, alpha, alphai, beta, betai, transA, transB, dirA, baseA, graph, file}};
    inline constexpr routine bsrsm2{t, {M, N, block_dim, alpha, alphai, diag, uplo, policy, transA, transB, dirA, baseA, graph, file}};
    inline constexpr list spmm = {M, N, K, alpha, alphai, beta, betai, transA, transB, orderB, orderC, ld_multiplier_B, ld_multiplier_C, baseA, spmm_alg, graph, preprocess, file};
    inline constexpr routine coomm{iabct, spmm};
    inline constexpr routine cscmm{ijabct, spmm};
    inline constexpr routine csrmm = cscmm;
    inline constexpr list spsm = {M, N, K, alpha, alphai, transA, transB, orderB, orderC, ld_multiplier_B, ld_multiplier_C, diag, uplo, baseA, spsm_alg, file};
    inline constexpr routine coosm{it, spsm};
    inline constexpr routine csrsm{ijt, spsm};
    inline constexpr routine cscsm = csrsm;
    inline constexpr routine gemmi{t, {M, N, K, alpha, alphai, beta, betai, graph, file}};
    inline constexpr list sddmm = {M, N, K, alpha, alphai, beta, betai, transA, transB, orderA, orderB, ld_multiplier_A, ld_multiplier_B, baseC, sddmm_alg, graph, preprocess, file};
    inline constexpr routine sddmm_coo{iabct, sddmm};
    inline constexpr routine sddmm_coo_aos = sddmm_coo;
    inline constexpr routine sddmm_csc{ijabct, sddmm};
    inline constexpr routine sddmm_csr = sddmm_csc;

    // Extra and preconditioners
    inline constexpr routine csrgeam{t, {M, N, alpha, alphai, beta, betai, baseA, baseB, baseC, file}};
    // The benchmark constructs B = transpose(A), so N is a result, not an input.
    inline constexpr routine csrgemm{t, {M, K, transA, transB, baseA, baseB, baseC, file}};
    inline constexpr routine bsric02{t, {M, block_dim, dirA, policy, baseA, file}};
    inline constexpr routine bsrilu02{t, {M, block_dim, numericboost, boosttol, boostval, boostvali, dirA, policy, baseA, file}};
    inline constexpr routine csric02{t, {M, policy, baseA, file}};
    inline constexpr routine csrilu02{t, {M, numericboost, boosttol, boostval, boostvali, policy, baseA, file}};
    inline constexpr routine gtsv2{t, {M, N, ld_multiplier_A}};
    inline constexpr routine gtsv2_nopivot = gtsv2;
    inline constexpr routine gtsv2_strided_batch{t, {M, batch_count, ld_multiplier_A}};
    inline constexpr routine gtsv_interleaved_batch{t, {M, batch_count, gtsv_alg}};
    inline constexpr routine gpsv_interleaved_batch{t, {M, batch_count, gpsv_alg}};

    // Conversion
    inline constexpr routine bsr2csr{t, {M, N, block_dim, baseA, baseB, dirA, graph, file}};
    inline constexpr routine csr2coo{t, {M, N, baseA, graph, file}};
    inline constexpr routine csr2csc{t, {M, N, action, baseA, file}};
    inline constexpr routine csr2hyb{t, {M, N, baseA, part, ell_width, file}};
    inline constexpr routine csr2bsr{t, {M, N, block_dim, baseA, baseB, dirA, file}};
    inline constexpr routine csr2gebsr{t, {M, N, row_block_dimA, col_block_dimA, baseA, baseB, dirA, file}};
    inline constexpr routine csr2csr_compress{t, {M, N, tol, toli, baseA, file}};
    inline constexpr routine coo2csr = csr2coo;
    inline constexpr routine hyb2csr{t, {M, N, baseA, file}};
    inline constexpr list to_dense = {M, N, orderA, baseA, sparse2dense, file};
    inline constexpr routine csr2dense{ijt, to_dense};
    inline constexpr routine csc2dense = csr2dense;
    inline constexpr routine coo2dense{it, to_dense};
    inline constexpr list from_dense = {M, N, orderA, baseA, dense2sparse};
    inline constexpr routine dense2csr{ijt, from_dense};
    inline constexpr routine dense2csc = dense2csr;
    inline constexpr routine dense2coo{it, from_dense};
    inline constexpr routine gebsr2csr = csr2gebsr;
    inline constexpr routine gebsr2gebsc{t, {M, N, row_block_dimA, col_block_dimA, action, baseA, file}};
    inline constexpr routine gebsr2gebsr{t, {M, N, row_block_dimA, col_block_dimA, row_block_dimB, col_block_dimB, baseA, baseB, dirA, file}};
    // clang-format on
}
