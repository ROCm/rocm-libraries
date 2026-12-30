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

// Host helpers shared by the planners of the KE backend.

#ifndef HIPTENSOR_BACKENDS_KE_KE_COMMON_HPP
#define HIPTENSOR_BACKENDS_KE_KE_COMMON_HPP

#include <string>

#include "../common/backend.hpp"
#include "ke_backend.hpp"

namespace hiptensor
{
    namespace ke
    {
        // The unary operators the KE kernels apply (to real data).
        inline bool isUnaryOperator(hiptensorOperator_t op)
        {
            switch(op)
            {
            case HIPTENSOR_OP_IDENTITY:
            case HIPTENSOR_OP_SQRT:
            case HIPTENSOR_OP_RELU:
            case HIPTENSOR_OP_CONJ:
            case HIPTENSOR_OP_RCP:
            case HIPTENSOR_OP_SIGMOID:
            case HIPTENSOR_OP_TANH:
            case HIPTENSOR_OP_EXP:
            case HIPTENSOR_OP_LOG:
            case HIPTENSOR_OP_ABS:
            case HIPTENSOR_OP_NEG:
            case HIPTENSOR_OP_SIN:
            case HIPTENSOR_OP_COS:
            case HIPTENSOR_OP_TAN:
            case HIPTENSOR_OP_SINH:
            case HIPTENSOR_OP_COSH:
            case HIPTENSOR_OP_ASIN:
            case HIPTENSOR_OP_ACOS:
            case HIPTENSOR_OP_ATAN:
            case HIPTENSOR_OP_ASINH:
            case HIPTENSOR_OP_ACOSH:
            case HIPTENSOR_OP_ATANH:
            case HIPTENSOR_OP_CEIL:
            case HIPTENSOR_OP_FLOOR:
                return true;
            default:
                return false;
            }
        }

        inline bool isBinaryOperator(hiptensorOperator_t op)
        {
            return op == HIPTENSOR_OP_ADD || op == HIPTENSOR_OP_MUL || op == HIPTENSOR_OP_MAX
                   || op == HIPTENSOR_OP_MIN;
        }

        inline bool isRealType(hiptensorDataType_t type)
        {
            return type == HIPTENSOR_R_16F || type == HIPTENSOR_R_16BF || type == HIPTENSOR_R_32F
                   || type == HIPTENSOR_R_64F;
        }

        inline backend::KernelId makeKernelId(std::string const& spec)
        {
            backend::KernelId id;
            id.backend   = backend::kKeBackendName;
            id.specKey   = spec;
            id.kernelAbi = kKernelAbi;
            id.uid       = backend::kernelUid(id.backend, id.specKey, id.kernelAbi);
            return id;
        }
    } // namespace ke
} // namespace hiptensor

#endif // HIPTENSOR_BACKENDS_KE_KE_COMMON_HPP
