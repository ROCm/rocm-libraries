/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2026 Advanced Micro Devices, Inc. All rights reserved.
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
 *******************************************************************************/

// The unary and binary operators of the KE kernels, in the compute type (f32 or f64), selected by
// a hiptensorOperator_t value. Sigmoid is 1 / (1 + e^-x) for x >= 0 and e^x / (1 + e^x) below, so
// that large negative arguments keep their small results; ReLU is x > 0 ? x : 0; MAX and MIN
// return the other operand when one is NaN (fmax, fmin).

#ifndef HIPTENSOR_BACKENDS_KE_DEVICE_KE_OPS_HPP
#define HIPTENSOR_BACKENDS_KE_DEVICE_KE_OPS_HPP

#include <hip/hip_runtime.h>

#include <hiptensor/hiptensor_types.h>

namespace hiptensor
{
    namespace ke
    {
        template <typename C>
        __device__ __forceinline__ C unaryOp(C x, int32_t op)
        {
            switch(op)
            {
            case HIPTENSOR_OP_SQRT:
                return sqrt(x);
            case HIPTENSOR_OP_RELU:
                return x > C(0) ? x : C(0);
            case HIPTENSOR_OP_RCP:
                return C(1) / x;
            case HIPTENSOR_OP_SIGMOID:
                if(x >= C(0))
                {
                    return C(1) / (C(1) + exp(-x));
                }
                else
                {
                    C const e = exp(x);
                    return e / (C(1) + e);
                }
            case HIPTENSOR_OP_TANH:
                return tanh(x);
            case HIPTENSOR_OP_EXP:
                return exp(x);
            case HIPTENSOR_OP_LOG:
                return log(x);
            case HIPTENSOR_OP_ABS:
                return fabs(x);
            case HIPTENSOR_OP_NEG:
                return -x;
            case HIPTENSOR_OP_SIN:
                return sin(x);
            case HIPTENSOR_OP_COS:
                return cos(x);
            case HIPTENSOR_OP_TAN:
                return tan(x);
            case HIPTENSOR_OP_SINH:
                return sinh(x);
            case HIPTENSOR_OP_COSH:
                return cosh(x);
            case HIPTENSOR_OP_ASIN:
                return asin(x);
            case HIPTENSOR_OP_ACOS:
                return acos(x);
            case HIPTENSOR_OP_ATAN:
                return atan(x);
            case HIPTENSOR_OP_ASINH:
                return asinh(x);
            case HIPTENSOR_OP_ACOSH:
                return acosh(x);
            case HIPTENSOR_OP_ATANH:
                return atanh(x);
            case HIPTENSOR_OP_CEIL:
                return ceil(x);
            case HIPTENSOR_OP_FLOOR:
                return floor(x);
            default: // HIPTENSOR_OP_IDENTITY, HIPTENSOR_OP_CONJ of real data
                return x;
            }
        }

        template <typename C>
        __device__ __forceinline__ C binaryOp(C a, C b, int32_t op)
        {
            switch(op)
            {
            case HIPTENSOR_OP_MUL:
                return a * b;
            case HIPTENSOR_OP_MAX:
                return fmax(a, b);
            case HIPTENSOR_OP_MIN:
                return fmin(a, b);
            default: // HIPTENSOR_OP_ADD
                return a + b;
            }
        }
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_DEVICE_KE_OPS_HPP
