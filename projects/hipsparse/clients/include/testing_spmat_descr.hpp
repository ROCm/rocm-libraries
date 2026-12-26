/* ************************************************************************
 * Copyright (C) 2020-2026 Advanced Micro Devices, Inc. All rights Reserved.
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
#ifndef TESTING_SPMAT_DESCR_HPP
#define TESTING_SPMAT_DESCR_HPP

#include "hipsparse_test_unique_ptr.hpp"
#ifdef GOOGLE_TEST
#include <gtest/gtest.h>
#endif
#include <hipsparse.h>

#include "hipsparse_arguments.hpp"
#include "utility.hpp"

#include <iostream>

using namespace hipsparse_test;

void testing_spmat_descr(void)
{
#if(!defined(CUDART_VERSION) || CUDART_VERSION >= 11000)
    int m    = 2;
    int n    = 2;
    int nnzC = 4;

    // C
    std::vector<int>   hcsr_row_ptrC = {0, 2, 4};
    std::vector<int>   hcsr_col_indC = {0, 2, 0, 1};
    std::vector<float> hcsr_valC     = {5.0f, 6.0f, 7.0f, 8.0f, 1.0f, 2.0f};

    auto dcsr_row_ptrC_managed
        = hipsparse_unique_ptr{device_malloc((m + 1) * sizeof(int)), device_free};
    auto dcsr_col_indC_managed
        = hipsparse_unique_ptr{device_malloc(nnzC * sizeof(int)), device_free};
    auto dcsr_valC_managed = hipsparse_unique_ptr{device_malloc(nnzC * sizeof(float)), device_free};

    int*   dcsr_row_ptrC = (int*)dcsr_row_ptrC_managed.get();
    int*   dcsr_col_indC = (int*)dcsr_col_indC_managed.get();
    float* dcsr_valC     = (float*)dcsr_valC_managed.get();

    CHECK_HIP_ERROR(hipMemcpy(
        dcsr_row_ptrC, hcsr_row_ptrC.data(), (m + 1) * sizeof(int), hipMemcpyHostToDevice));
    CHECK_HIP_ERROR(
        hipMemcpy(dcsr_col_indC, hcsr_col_indC.data(), nnzC * sizeof(int), hipMemcpyHostToDevice));
    CHECK_HIP_ERROR(
        hipMemcpy(dcsr_valC, hcsr_valC.data(), nnzC * sizeof(float), hipMemcpyHostToDevice));

    hipsparseSpMatDescr_t matA, matB, matC, matD, matE, matF, matG, matH, matI, matJ, matK, matL,
        matM, matN, matO;

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matA,
                                             0,
                                             0,
                                             0,
                                             NULL,
                                             NULL,
                                             NULL,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matB,
                                             m,
                                             n,
                                             0,
                                             NULL,
                                             NULL,
                                             NULL,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matC,
                                             0,
                                             0,
                                             0,
                                             dcsr_row_ptrC,
                                             NULL,
                                             NULL,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matD,
                                             m,
                                             n,
                                             0,
                                             dcsr_row_ptrC,
                                             NULL,
                                             NULL,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matE,
                                             m,
                                             n,
                                             nnzC,
                                             dcsr_row_ptrC,
                                             dcsr_col_indC,
                                             dcsr_valC,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matF,
                                             m,
                                             n,
                                             0,
                                             NULL,
                                             dcsr_col_indC,
                                             dcsr_valC,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matG,
                                             0,
                                             0,
                                             0,
                                             NULL,
                                             dcsr_col_indC,
                                             dcsr_valC,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matH,
                                             m,
                                             n,
                                             0,
                                             NULL,
                                             NULL,
                                             dcsr_valC,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matI,
                                             0,
                                             0,
                                             0,
                                             NULL,
                                             NULL,
                                             dcsr_valC,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matJ,
                                             m,
                                             n,
                                             0,
                                             NULL,
                                             dcsr_col_indC,
                                             NULL,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matK,
                                             0,
                                             0,
                                             0,
                                             NULL,
                                             dcsr_col_indC,
                                             NULL,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matL,
                                             m,
                                             n,
                                             0,
                                             dcsr_row_ptrC,
                                             dcsr_col_indC,
                                             NULL,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matM,
                                             0,
                                             0,
                                             0,
                                             dcsr_row_ptrC,
                                             dcsr_col_indC,
                                             NULL,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matN,
                                             m,
                                             n,
                                             0,
                                             dcsr_row_ptrC,
                                             NULL,
                                             dcsr_valC,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    CHECK_HIPSPARSE_ERROR(hipsparseCreateCsr(&matO,
                                             0,
                                             0,
                                             0,
                                             dcsr_row_ptrC,
                                             NULL,
                                             dcsr_valC,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_32I,
                                             HIPSPARSE_INDEX_BASE_ZERO,
                                             HIP_R_32F));

    // destroy matrix/vector descriptors
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matA));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matB));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matC));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matD));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matE));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matF));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matG));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matH));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matI));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matJ));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matK));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matL));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matM));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matN));
    CHECK_HIPSPARSE_ERROR(hipsparseDestroySpMat(matO));

#endif
}

#endif // TESTING_SPMAT_DESCR_HPP
