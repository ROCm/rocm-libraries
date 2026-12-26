/*! \file */
/* ************************************************************************
 * Copyright (C) 2019-2026 Advanced Micro Devices, Inc. All rights Reserved.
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
#ifndef TYPE_DISPATCH_HPP
#define TYPE_DISPATCH_HPP

#include "hipsparse-bfloat16.h"
#include "hipsparse-float16.h"
#include "hipsparse_arguments.hpp"
#include <hipsparse/hipsparse.h>

// ----------------------------------------------------------------------------
// Calls TEST template based on the argument types. TEST<> is expected to
// return a functor which takes a const Arguments& argument. If the types do
// not match a recognized type combination, then TEST<void> is called.  This
// function returns the same type as TEST<...>{}(arg), usually bool or void.
// ----------------------------------------------------------------------------

// Simple functions which take only one datatype
//
// Even if the function can take mixed datatypes, this function can handle the
// cases where the types are uniform, in which case one template type argument
// is passed to TEST, and the rest are assumed to match the first.
template <template <typename...> class TEST>
auto hipsparse_simple_dispatch(const Arguments& arg)
{
    switch(arg.compute_type)
    {
    case HIP_R_32F:
        return TEST<float>{}(arg);
    case HIP_R_64F:
        return TEST<double>{}(arg);
    case HIP_C_32F:
        return TEST<hipComplex>{}(arg);
    case HIP_C_64F:
        return TEST<hipDoubleComplex>{}(arg);
    default:
        return TEST<void>{}(arg);
    }
    return TEST<void>{}(arg);
}

template <template <typename...> class TEST>
auto hipsparse_it_dispatch(const Arguments& arg)
{
    const auto I = arg.index_type_I;
    if(I == HIPSPARSE_INDEX_32I)
    {
        switch(arg.compute_type)
        {
        case HIP_R_32F:
            return TEST<int32_t, float>{}(arg);
        case HIP_R_64F:
            return TEST<int32_t, double>{}(arg);
        case HIP_C_32F:
            return TEST<int32_t, hipComplex>{}(arg);
        case HIP_C_64F:
            return TEST<int32_t, hipDoubleComplex>{}(arg);
        default:
            return TEST<void>{}(arg);
        }
    }
    else if(I == HIPSPARSE_INDEX_64I)
    {
        switch(arg.compute_type)
        {
        case HIP_R_32F:
            return TEST<int64_t, float>{}(arg);
        case HIP_R_64F:
            return TEST<int64_t, double>{}(arg);
        case HIP_C_32F:
            return TEST<int64_t, hipComplex>{}(arg);
        case HIP_C_64F:
            return TEST<int64_t, hipDoubleComplex>{}(arg);
        default:
            return TEST<void>{}(arg);
        }
    }

    return TEST<void>{}(arg);
}

// Dispatch for hipsparseGather. Gather supports uniform precisions only, so X,
// Y and the compute type are identical: we only need the index type I and the
// element type T. The set of valid element types is wider than the default
// hipsparse_it_dispatch (adds int8, fp16, and bf16).
template <template <typename...> class TEST>
auto hipsparse_gather_dispatch(const Arguments& arg)
{
    const auto I = arg.index_type_I;
    if(I == HIPSPARSE_INDEX_32I)
    {
        switch(arg.compute_type)
        {
        case HIP_R_8I:
            return TEST<int32_t, int8_t>{}(arg);
        case HIP_R_16F:
            return TEST<int32_t, hipsparseFloat16>{}(arg);
        case HIP_R_16BF:
            return TEST<int32_t, hipsparseBfloat16>{}(arg);
        case HIP_R_32F:
            return TEST<int32_t, float>{}(arg);
        case HIP_R_64F:
            return TEST<int32_t, double>{}(arg);
        case HIP_C_32F:
            return TEST<int32_t, hipComplex>{}(arg);
        case HIP_C_64F:
            return TEST<int32_t, hipDoubleComplex>{}(arg);
        default:
            return TEST<void>{}(arg);
        }
    }
    else if(I == HIPSPARSE_INDEX_64I)
    {
        switch(arg.compute_type)
        {
        case HIP_R_8I:
            return TEST<int64_t, int8_t>{}(arg);
        case HIP_R_16F:
            return TEST<int64_t, hipsparseFloat16>{}(arg);
        case HIP_R_16BF:
            return TEST<int64_t, hipsparseBfloat16>{}(arg);
        case HIP_R_32F:
            return TEST<int64_t, float>{}(arg);
        case HIP_R_64F:
            return TEST<int64_t, double>{}(arg);
        case HIP_C_32F:
            return TEST<int64_t, hipComplex>{}(arg);
        case HIP_C_64F:
            return TEST<int64_t, hipDoubleComplex>{}(arg);
        default:
            return TEST<void>{}(arg);
        }
    }

    return TEST<void>{}(arg);
}

template <template <typename...> class TEST>
auto hipsparse_ijt_dispatch(const Arguments& arg)
{
    const auto I = arg.index_type_I;
    const auto J = arg.index_type_J;

    if(I == HIPSPARSE_INDEX_32I && J == HIPSPARSE_INDEX_32I)
    {
        switch(arg.compute_type)
        {
        case HIP_R_32F:
            return TEST<int32_t, int32_t, float>{}(arg);
        case HIP_R_64F:
            return TEST<int32_t, int32_t, double>{}(arg);
        case HIP_C_32F:
            return TEST<int32_t, int32_t, hipComplex>{}(arg);
        case HIP_C_64F:
            return TEST<int32_t, int32_t, hipDoubleComplex>{}(arg);
        default:
            return TEST<void>{}(arg);
        }
    }
    else if(I == HIPSPARSE_INDEX_64I && J == HIPSPARSE_INDEX_32I)
    {
        switch(arg.compute_type)
        {
        case HIP_R_32F:
            return TEST<int64_t, int32_t, float>{}(arg);
        case HIP_R_64F:
            return TEST<int64_t, int32_t, double>{}(arg);
        case HIP_C_32F:
            return TEST<int64_t, int32_t, hipComplex>{}(arg);
        case HIP_C_64F:
            return TEST<int64_t, int32_t, hipDoubleComplex>{}(arg);
        default:
            return TEST<void>{}(arg);
        }
    }
    else if(I == HIPSPARSE_INDEX_64I && J == HIPSPARSE_INDEX_64I)
    {
        switch(arg.compute_type)
        {
        case HIP_R_32F:
            return TEST<int64_t, int64_t, float>{}(arg);
        case HIP_R_64F:
            return TEST<int64_t, int64_t, double>{}(arg);
        case HIP_C_32F:
            return TEST<int64_t, int64_t, hipComplex>{}(arg);
        case HIP_C_64F:
            return TEST<int64_t, int64_t, hipDoubleComplex>{}(arg);
        default:
            return TEST<void>{}(arg);
        }
    }

    return TEST<void>{}(arg);
}

template <template <typename...> class TEST>
auto hipsparse_scatter_dispatch(const Arguments& arg)
{
    const auto I = arg.index_type_I;
    if(I == HIPSPARSE_INDEX_32I)
    {
        switch(arg.compute_type)
        {
        case HIP_R_8I:
            return TEST<int32_t, int8_t>{}(arg);
        case HIP_R_16F:
            return TEST<int32_t, hipsparseFloat16>{}(arg);
        case HIP_R_16BF:
            return TEST<int32_t, hipsparseBfloat16>{}(arg);
        case HIP_R_32F:
            return TEST<int32_t, float>{}(arg);
        case HIP_R_64F:
            return TEST<int32_t, double>{}(arg);
        case HIP_C_32F:
            return TEST<int32_t, hipComplex>{}(arg);
        case HIP_C_64F:
            return TEST<int32_t, hipDoubleComplex>{}(arg);
        default:
            return TEST<void>{}(arg);
        }
    }
    else if(I == HIPSPARSE_INDEX_64I)
    {
        switch(arg.compute_type)
        {
        case HIP_R_8I:
            return TEST<int64_t, int8_t>{}(arg);
        case HIP_R_16F:
            return TEST<int64_t, hipsparseFloat16>{}(arg);
        case HIP_R_16BF:
            return TEST<int64_t, hipsparseBfloat16>{}(arg);
        case HIP_R_32F:
            return TEST<int64_t, float>{}(arg);
        case HIP_R_64F:
            return TEST<int64_t, double>{}(arg);
        case HIP_C_32F:
            return TEST<int64_t, hipComplex>{}(arg);
        case HIP_C_64F:
            return TEST<int64_t, hipDoubleComplex>{}(arg);
        default:
            return TEST<void>{}(arg);
        }
    }

    return TEST<void>{}(arg);
}

// Dispatch for hipsparseAxpby: selects a <I, X, Y, T> template instantiation
// based on the valid (uniform and mixed) precision combinations supported by
// hipsparseAxpby. Each routine that needs an <I, X, Y, T> dispatch should
// define its own routine-specific dispatch so that different routines with the
// same template parameter structure can advertise different sets of valid
// precision combinations (including mixed precisions).
template <template <typename...> class TEST>
auto hipsparse_axpby_dispatch(const Arguments& arg)
{
    const auto I = arg.index_type_I;
    const auto X = arg.x_type;
    const auto Y = arg.y_type;
    const auto T = arg.compute_type;

    if(I == HIPSPARSE_INDEX_32I)
    {
        if(X == HIP_R_16F && Y == HIP_R_16F && T == HIP_R_32F)
        {
            return TEST<int32_t, hipsparseFloat16, hipsparseFloat16, float>{}(arg);
        }
        if(X == HIP_R_16BF && Y == HIP_R_16BF && T == HIP_R_32F)
        {
            return TEST<int32_t, hipsparseBfloat16, hipsparseBfloat16, float>{}(arg);
        }
        if(X == HIP_R_32F && Y == HIP_R_32F && T == HIP_R_32F)
        {
            return TEST<int32_t, float, float, float>{}(arg);
        }
        if(X == HIP_R_64F && Y == HIP_R_64F && T == HIP_R_64F)
        {
            return TEST<int32_t, double, double, double>{}(arg);
        }
        if(X == HIP_C_32F && Y == HIP_C_32F && T == HIP_C_32F)
        {
            return TEST<int32_t, hipComplex, hipComplex, hipComplex>{}(arg);
        }
        if(X == HIP_C_64F && Y == HIP_C_64F && T == HIP_C_64F)
        {
            return TEST<int32_t, hipDoubleComplex, hipDoubleComplex, hipDoubleComplex>{}(arg);
        }
    }
    else if(I == HIPSPARSE_INDEX_64I)
    {
        if(X == HIP_R_16F && Y == HIP_R_16F && T == HIP_R_32F)
        {
            return TEST<int64_t, hipsparseFloat16, hipsparseFloat16, float>{}(arg);
        }
        if(X == HIP_R_16BF && Y == HIP_R_16BF && T == HIP_R_32F)
        {
            return TEST<int64_t, hipsparseBfloat16, hipsparseBfloat16, float>{}(arg);
        }
        if(X == HIP_R_32F && Y == HIP_R_32F && T == HIP_R_32F)
        {
            return TEST<int64_t, float, float, float>{}(arg);
        }
        if(X == HIP_R_64F && Y == HIP_R_64F && T == HIP_R_64F)
        {
            return TEST<int64_t, double, double, double>{}(arg);
        }
        if(X == HIP_C_32F && Y == HIP_C_32F && T == HIP_C_32F)
        {
            return TEST<int64_t, hipComplex, hipComplex, hipComplex>{}(arg);
        }
        if(X == HIP_C_64F && Y == HIP_C_64F && T == HIP_C_64F)
        {
            return TEST<int64_t, hipDoubleComplex, hipDoubleComplex, hipDoubleComplex>{}(arg);
        }
    }

    return TEST<void>{}(arg);
}

template <template <typename...> class TEST>
auto hipsparse_spvv_dispatch(const Arguments& arg)
{
    const auto I = arg.index_type_I;
    const auto X = arg.x_type;
    const auto Y = arg.y_type;
    const auto T = arg.compute_type;

    // hipsparseSpVV requires x and y element types to match.
    if(X != Y)
    {
        return TEST<void>{}(arg);
    }

    if(I == HIPSPARSE_INDEX_32I)
    {
        if(X == HIP_R_32F && T == HIP_R_32F)
            return TEST<int32_t, float, float, float>{}(arg);
        if(X == HIP_R_64F && T == HIP_R_64F)
            return TEST<int32_t, double, double, double>{}(arg);
        if(X == HIP_C_32F && T == HIP_C_32F)
            return TEST<int32_t, hipComplex, hipComplex, hipComplex>{}(arg);
        if(X == HIP_C_64F && T == HIP_C_64F)
            return TEST<int32_t, hipDoubleComplex, hipDoubleComplex, hipDoubleComplex>{}(arg);
        if(X == HIP_R_8I && T == HIP_R_32I)
            return TEST<int32_t, int8_t, int8_t, int32_t>{}(arg);
        if(X == HIP_R_8I && T == HIP_R_32F)
            return TEST<int32_t, int8_t, int8_t, float>{}(arg);
        if(X == HIP_R_16F && T == HIP_R_32F)
            return TEST<int32_t, hipsparseFloat16, hipsparseFloat16, float>{}(arg);
        if(X == HIP_R_16BF && T == HIP_R_32F)
            return TEST<int32_t, hipsparseBfloat16, hipsparseBfloat16, float>{}(arg);
        return TEST<void>{}(arg);
    }
    else if(I == HIPSPARSE_INDEX_64I)
    {
        if(X == HIP_R_32F && T == HIP_R_32F)
            return TEST<int64_t, float, float, float>{}(arg);
        if(X == HIP_R_64F && T == HIP_R_64F)
            return TEST<int64_t, double, double, double>{}(arg);
        if(X == HIP_C_32F && T == HIP_C_32F)
            return TEST<int64_t, hipComplex, hipComplex, hipComplex>{}(arg);
        if(X == HIP_C_64F && T == HIP_C_64F)
            return TEST<int64_t, hipDoubleComplex, hipDoubleComplex, hipDoubleComplex>{}(arg);
        if(X == HIP_R_8I && T == HIP_R_32I)
            return TEST<int64_t, int8_t, int8_t, int32_t>{}(arg);
        if(X == HIP_R_8I && T == HIP_R_32F)
            return TEST<int64_t, int8_t, int8_t, float>{}(arg);
        if(X == HIP_R_16F && T == HIP_R_32F)
            return TEST<int64_t, hipsparseFloat16, hipsparseFloat16, float>{}(arg);
        if(X == HIP_R_16BF && T == HIP_R_32F)
            return TEST<int64_t, hipsparseBfloat16, hipsparseBfloat16, float>{}(arg);
        return TEST<void>{}(arg);
    }

    return TEST<void>{}(arg);
}

// Each operation defines its own precision combinations for both I and I,J formats.
template <template <typename...> class TEST, typename... Indices>
auto hipsparse_spmv_numeric_dispatch(const Arguments& arg)
{
    const auto A = arg.a_type;
    const auto X = arg.x_type;
    const auto Y = arg.y_type;
    const auto T = arg.compute_type;

    if(A == HIP_R_32F && X == HIP_R_32F && Y == HIP_R_32F && T == HIP_R_32F)
        return TEST<Indices..., float, float, float, float>{}(arg);
    if(A == HIP_R_64F && X == HIP_R_64F && Y == HIP_R_64F && T == HIP_R_64F)
        return TEST<Indices..., double, double, double, double>{}(arg);
    if(A == HIP_C_32F && X == HIP_C_32F && Y == HIP_C_32F && T == HIP_C_32F)
        return TEST<Indices..., hipComplex, hipComplex, hipComplex, hipComplex>{}(arg);
    if(A == HIP_C_64F && X == HIP_C_64F && Y == HIP_C_64F && T == HIP_C_64F)
        return TEST<Indices...,
                    hipDoubleComplex,
                    hipDoubleComplex,
                    hipDoubleComplex,
                    hipDoubleComplex>{}(arg);

    if(A == HIP_R_8I && X == HIP_R_8I && Y == HIP_R_32I && T == HIP_R_32I)
        return TEST<Indices..., int8_t, int8_t, int32_t, int32_t>{}(arg);
    if(A == HIP_R_8I && X == HIP_R_8I && Y == HIP_R_32F && T == HIP_R_32F)
        return TEST<Indices..., int8_t, int8_t, float, float>{}(arg);
    if(A == HIP_R_16F && X == HIP_R_16F && Y == HIP_R_32F && T == HIP_R_32F)
        return TEST<Indices..., hipsparseFloat16, hipsparseFloat16, float, float>{}(arg);
    if(A == HIP_R_16F && X == HIP_R_16F && Y == HIP_R_16F && T == HIP_R_32F)
        return TEST<Indices..., hipsparseFloat16, hipsparseFloat16, hipsparseFloat16, float>{}(arg);
    if(A == HIP_R_16BF && X == HIP_R_16BF && Y == HIP_R_32F && T == HIP_R_32F)
        return TEST<Indices..., hipsparseBfloat16, hipsparseBfloat16, float, float>{}(arg);
    if(A == HIP_R_16BF && X == HIP_R_16BF && Y == HIP_R_16BF && T == HIP_R_32F)
        return TEST<Indices..., hipsparseBfloat16, hipsparseBfloat16, hipsparseBfloat16, float>{}(
            arg);
    if(A == HIP_R_32F && X == HIP_R_64F && Y == HIP_R_64F && T == HIP_R_64F)
        return TEST<Indices..., float, double, double, double>{}(arg);
    if(A == HIP_C_32F && X == HIP_C_64F && Y == HIP_C_64F && T == HIP_C_64F)
        return TEST<Indices..., hipComplex, hipDoubleComplex, hipDoubleComplex, hipDoubleComplex>{}(
            arg);
    if(A == HIP_R_32F && X == HIP_C_32F && Y == HIP_C_32F && T == HIP_C_32F)
        return TEST<Indices..., float, hipComplex, hipComplex, hipComplex>{}(arg);
    if(A == HIP_R_64F && X == HIP_C_64F && Y == HIP_C_64F && T == HIP_C_64F)
        return TEST<Indices..., double, hipDoubleComplex, hipDoubleComplex, hipDoubleComplex>{}(
            arg);

    return TEST<void>{}(arg);
}

template <template <typename...> class TEST>
auto hipsparse_ijaxyt_spmv_dispatch(const Arguments& arg)
{
    const auto I = arg.index_type_I;
    const auto J = arg.index_type_J;
    if(I == HIPSPARSE_INDEX_32I && J == HIPSPARSE_INDEX_32I)
        return hipsparse_spmv_numeric_dispatch<TEST, int32_t, int32_t>(arg);
    if(I == HIPSPARSE_INDEX_64I && J == HIPSPARSE_INDEX_32I)
        return hipsparse_spmv_numeric_dispatch<TEST, int64_t, int32_t>(arg);
    if(I == HIPSPARSE_INDEX_64I && J == HIPSPARSE_INDEX_64I)
        return hipsparse_spmv_numeric_dispatch<TEST, int64_t, int64_t>(arg);
    return TEST<void>{}(arg);
}

template <template <typename...> class TEST>
auto hipsparse_iaxyt_spmv_dispatch(const Arguments& arg)
{
    if(arg.index_type_I == HIPSPARSE_INDEX_32I)
        return hipsparse_spmv_numeric_dispatch<TEST, int32_t>(arg);
    if(arg.index_type_I == HIPSPARSE_INDEX_64I)
        return hipsparse_spmv_numeric_dispatch<TEST, int64_t>(arg);
    return TEST<void>{}(arg);
}

template <template <typename...> class TEST, typename... Indices>
auto hipsparse_spmm_numeric_dispatch(const Arguments& arg)
{
    const auto A = arg.a_type;
    const auto B = arg.b_type;
    const auto C = arg.c_type;
    const auto T = arg.compute_type;

    if(A == HIP_R_32F && B == HIP_R_32F && C == HIP_R_32F && T == HIP_R_32F)
        return TEST<Indices..., float, float, float, float>{}(arg);
    if(A == HIP_R_64F && B == HIP_R_64F && C == HIP_R_64F && T == HIP_R_64F)
        return TEST<Indices..., double, double, double, double>{}(arg);
    if(A == HIP_C_32F && B == HIP_C_32F && C == HIP_C_32F && T == HIP_C_32F)
        return TEST<Indices..., hipComplex, hipComplex, hipComplex, hipComplex>{}(arg);
    if(A == HIP_C_64F && B == HIP_C_64F && C == HIP_C_64F && T == HIP_C_64F)
        return TEST<Indices...,
                    hipDoubleComplex,
                    hipDoubleComplex,
                    hipDoubleComplex,
                    hipDoubleComplex>{}(arg);

    if(A == HIP_R_8I && B == HIP_R_8I && C == HIP_R_32I && T == HIP_R_32I)
        return TEST<Indices..., int8_t, int8_t, int32_t, int32_t>{}(arg);
    if(A == HIP_R_8I && B == HIP_R_8I && C == HIP_R_32F && T == HIP_R_32F)
        return TEST<Indices..., int8_t, int8_t, float, float>{}(arg);
    if(A == HIP_R_16F && B == HIP_R_16F && C == HIP_R_32F && T == HIP_R_32F)
        return TEST<Indices..., hipsparseFloat16, hipsparseFloat16, float, float>{}(arg);
    if(A == HIP_R_16F && B == HIP_R_16F && C == HIP_R_16F && T == HIP_R_32F)
        return TEST<Indices..., hipsparseFloat16, hipsparseFloat16, hipsparseFloat16, float>{}(arg);
    if(A == HIP_R_16BF && B == HIP_R_16BF && C == HIP_R_32F && T == HIP_R_32F)
        return TEST<Indices..., hipsparseBfloat16, hipsparseBfloat16, float, float>{}(arg);
    if(A == HIP_R_16BF && B == HIP_R_16BF && C == HIP_R_16BF && T == HIP_R_32F)
        return TEST<Indices..., hipsparseBfloat16, hipsparseBfloat16, hipsparseBfloat16, float>{}(
            arg);

    return TEST<void>{}(arg);
}

template <template <typename...> class TEST>
auto hipsparse_ijabct_spmm_dispatch(const Arguments& arg)
{
    const auto I = arg.index_type_I;
    const auto J = arg.index_type_J;
    if(I == HIPSPARSE_INDEX_32I && J == HIPSPARSE_INDEX_32I)
        return hipsparse_spmm_numeric_dispatch<TEST, int32_t, int32_t>(arg);
    if(I == HIPSPARSE_INDEX_64I && J == HIPSPARSE_INDEX_32I)
        return hipsparse_spmm_numeric_dispatch<TEST, int64_t, int32_t>(arg);
    if(I == HIPSPARSE_INDEX_64I && J == HIPSPARSE_INDEX_64I)
        return hipsparse_spmm_numeric_dispatch<TEST, int64_t, int64_t>(arg);
    return TEST<void>{}(arg);
}

template <template <typename...> class TEST>
auto hipsparse_iabct_spmm_dispatch(const Arguments& arg)
{
    if(arg.index_type_I == HIPSPARSE_INDEX_32I)
        return hipsparse_spmm_numeric_dispatch<TEST, int32_t>(arg);
    if(arg.index_type_I == HIPSPARSE_INDEX_64I)
        return hipsparse_spmm_numeric_dispatch<TEST, int64_t>(arg);
    return TEST<void>{}(arg);
}

template <template <typename...> class TEST, typename... Indices>
auto hipsparse_sddmm_numeric_dispatch(const Arguments& arg)
{
    const auto A = arg.a_type;
    const auto B = arg.b_type;
    const auto C = arg.c_type;
    const auto T = arg.compute_type;

    if(A == HIP_R_32F && B == HIP_R_32F && C == HIP_R_32F && T == HIP_R_32F)
        return TEST<Indices..., float, float, float, float>{}(arg);
    if(A == HIP_R_64F && B == HIP_R_64F && C == HIP_R_64F && T == HIP_R_64F)
        return TEST<Indices..., double, double, double, double>{}(arg);
    if(A == HIP_C_32F && B == HIP_C_32F && C == HIP_C_32F && T == HIP_C_32F)
        return TEST<Indices..., hipComplex, hipComplex, hipComplex, hipComplex>{}(arg);
    if(A == HIP_C_64F && B == HIP_C_64F && C == HIP_C_64F && T == HIP_C_64F)
        return TEST<Indices...,
                    hipDoubleComplex,
                    hipDoubleComplex,
                    hipDoubleComplex,
                    hipDoubleComplex>{}(arg);

    if(A == HIP_R_16F && B == HIP_R_16F && C == HIP_R_32F && T == HIP_R_32F)
        return TEST<Indices..., hipsparseFloat16, hipsparseFloat16, float, float>{}(arg);
    if(A == HIP_R_16F && B == HIP_R_16F && C == HIP_R_16F && T == HIP_R_32F)
        return TEST<Indices..., hipsparseFloat16, hipsparseFloat16, hipsparseFloat16, float>{}(arg);
    if(A == HIP_R_16BF && B == HIP_R_16BF && C == HIP_R_32F && T == HIP_R_32F)
        return TEST<Indices..., hipsparseBfloat16, hipsparseBfloat16, float, float>{}(arg);
    if(A == HIP_R_16BF && B == HIP_R_16BF && C == HIP_R_16BF && T == HIP_R_32F)
        return TEST<Indices..., hipsparseBfloat16, hipsparseBfloat16, hipsparseBfloat16, float>{}(
            arg);

    return TEST<void>{}(arg);
}

template <template <typename...> class TEST>
auto hipsparse_ijabct_sddmm_dispatch(const Arguments& arg)
{
    const auto I = arg.index_type_I;
    const auto J = arg.index_type_J;
    if(I == HIPSPARSE_INDEX_32I && J == HIPSPARSE_INDEX_32I)
        return hipsparse_sddmm_numeric_dispatch<TEST, int32_t, int32_t>(arg);
    if(I == HIPSPARSE_INDEX_64I && J == HIPSPARSE_INDEX_32I)
        return hipsparse_sddmm_numeric_dispatch<TEST, int64_t, int32_t>(arg);
    if(I == HIPSPARSE_INDEX_64I && J == HIPSPARSE_INDEX_64I)
        return hipsparse_sddmm_numeric_dispatch<TEST, int64_t, int64_t>(arg);
    return TEST<void>{}(arg);
}

template <template <typename...> class TEST>
auto hipsparse_iabct_sddmm_dispatch(const Arguments& arg)
{
    if(arg.index_type_I == HIPSPARSE_INDEX_32I)
        return hipsparse_sddmm_numeric_dispatch<TEST, int32_t>(arg);
    if(arg.index_type_I == HIPSPARSE_INDEX_64I)
        return hipsparse_sddmm_numeric_dispatch<TEST, int64_t>(arg);
    return TEST<void>{}(arg);
}

#endif // TYPE_DISPATCH_HPP