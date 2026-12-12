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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/
#include <cstdio>

#include <hiptensor/hiptensor.h>

#include "data_types.hpp"
#include "logger.hpp"
#include "reduction_solution.hpp"
#include "reduction_solution_instances.hpp"
#include "reduction_solution_registry.hpp"
#include "reduction_type_support.hpp"

// Checks, when a reduction plan is created (or its workspace estimated), that the CK reduction
// kernels can run the operation, so that an unsupported problem is reported then rather than when
// it is executed: the data types and compute type must be ones the kernels serve, and a reduction
// that reduces at least one mode needs a kernel instance for the rank of A, the number of reduced
// modes and the reduction operator. A reduction that keeps every mode of A runs on the elementwise
// kernels or the reduction epilogue (see hiptensor::ckbackend::reduce), which
// reductionKeepAllModesCheckPlan checks.
hiptensorStatus_t reductionCheckPlan(const hiptensorOperationDescriptor_t desc,
                                     char const*                          apiFuncName)
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();
    char  msg[256];

    if(desc == nullptr || desc->mDescA == nullptr || desc->mDescC == nullptr
       || desc->mDescD == nullptr)
    {
        snprintf(msg,
                 sizeof(msg),
                 "Initialization Error : the reduction has no descriptor of A, C or D (%s)",
                 hiptensorGetErrorString(HIPTENSOR_STATUS_NOT_INITIALIZED));
        logger->logError(apiFuncName, msg);
        return HIPTENSOR_STATUS_NOT_INITIALIZED;
    }

    if(!hiptensor::isSupportedReductionTypeCombination(
           desc->mDescA->mType, desc->mDescC->mType, desc->mDescD->mType, desc->mDescCompute))
    {
        auto errorCode = HIPTENSOR_STATUS_NOT_SUPPORTED;
        snprintf(msg,
                 sizeof(msg),
                 "Unsupported Data Type Error : The combination of data types of A, C and D "
                 "and compute type is not supported. (%s)",
                 hiptensorGetErrorString(errorCode));
        logger->logError(apiFuncName, msg);
        return errorCode;
    }

    auto const rankA = desc->mDescA->mLengths.size();
    auto const rankD = desc->mDescD->mLengths.size();
    if(rankA == rankD)
    {
        return HIPTENSOR_STATUS_SUCCESS;
    }

    auto& instances = hiptensor::ReductionSolutionInstances::instance();
    auto  solutionQ
        = instances->querySolutions(desc->mDescA->mType,
                                    hiptensor::reductionKernelComputeType(desc->mDescCompute),
                                    desc->mDescD->mType,
                                    static_cast<int>(rankA),
                                    static_cast<int>(rankA - rankD),
                                    desc->mOpAC,
                                    true,
                                    false);
    if(solutionQ.solutionCount() == 0)
    {
        auto errorCode = HIPTENSOR_STATUS_NOT_SUPPORTED;
        snprintf(msg,
                 sizeof(msg),
                 "No reduction kernel reduces %zu of the %zu modes of A with these data types and "
                 "operator (%s)",
                 rankA - rankD,
                 rankA,
                 hiptensorGetErrorString(errorCode));
        logger->logError(apiFuncName, msg);
        return errorCode;
    }

    return HIPTENSOR_STATUS_SUCCESS;
}
