/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2023-2026 Advanced Micro Devices, Inc. All rights reserved.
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
#include <hiptensor/hiptensor.h>

#include "api_boundary.hpp"
#include "backends/ck/ck_backend.hpp"
#include "backends/common/registry.hpp"
#include "elementwise_solution.hpp"
#include "elementwise_solution_instances.hpp"
#include "elementwise_solution_registry.hpp"
#include "elementwise_type_support.hpp"
#include "elementwise_zero_scales.hpp"
#include "handle.hpp"
#include "logger.hpp"

#include "hiptensor_options.hpp"
#include "plancache_autotune.hpp"

hiptensorStatus_t hiptensorPermute(const hiptensorHandle_t handle,
                                   const hiptensorPlan_t   plan,
                                   const void*             alpha,
                                   const void*             A,
                                   void*                   B,
                                   const hipStream_t       stream)
try
{
    hiptensor::backend::LaunchConfig cfg;
    cfg.stream = stream;

    // Plans run on the backend selected when they were created.
    if(handle == nullptr || plan == nullptr || plan->mBackend == nullptr)
    {
        return hiptensor::ckbackend::permute(handle, plan, alpha, A, B, cfg);
    }

    hiptensor::backend::Scalars scalars;
    scalars.alpha = alpha;

    hiptensor::backend::Buffers buffers;
    buffers.A   = A;
    buffers.out = B;

    return hiptensor::backend::executePlan("hiptensorPermute",
                                           hiptensor::backend::OpKind::Permute,
                                           handle,
                                           plan,
                                           scalars,
                                           buffers,
                                           nullptr,
                                           0,
                                           cfg);
}
catch(...)
{
    return hiptensor::statusFromException("hiptensorPermute");
}

hiptensorStatus_t hiptensor::ckbackend::permute(hiptensorHandle_t            handle,
                                                hiptensorPlan_t              plan,
                                                void const*                  alpha,
                                                void const*                  A,
                                                void*                        B,
                                                backend::LaunchConfig const& cfg)
{
    hipStream_t const stream = cfg.stream;

    using hiptensor::Logger;
    auto& logger = Logger::instance();

    using hiptensor::PlancacheAutotuneMgr;
    auto& autotuneMgr = PlancacheAutotuneMgr::instance();

    hiptensorOperationDescriptor_t    opDes      = plan->mOpDesc;
    const hiptensorTensorDescriptor_t descA      = opDes->mDescA;
    const int32_t*                    modeA      = opDes->mModeA.data();
    const hiptensorTensorDescriptor_t descB      = opDes->mDescB;
    const int32_t*                    modeB      = opDes->mModeB.data();
    const hiptensorDataType_t         typeScalar = opDes->mScalarType;

    // Log API access
    char msg[2048];
    snprintf(msg,
             sizeof(msg),
             "handle=%p, alpha=%p, A=%p, descA=%p, modeA=%p, B=%p, descB=%p, modeB=%p, "
             "typeScalar=0x%02X, stream=%p",
             handle,
             alpha,
             A,
             descA,
             modeA,
             B,
             descB,
             modeB,
             (unsigned int)typeScalar,
             stream);

    logger->logAPITrace("hiptensorPermute", msg);

    hiptensorStatus_t checkResult = HIPTENSOR_STATUS_SUCCESS;
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, handle);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, alpha);
    // A is not read when alpha is zero, and may then be nullptr.
    if(!hiptensor::isZeroElementwiseScale(alpha, typeScalar))
    {
        CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, A);
    }
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descA);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, modeA);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, B);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descB);
    CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, modeB);

    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    checkResult = hiptensor::checkHandleDevice(handle, "hiptensorPermute");
    if(checkResult != HIPTENSOR_STATUS_SUCCESS)
    {
        return checkResult;
    }

    if(!hiptensor::isSupportedElementwiseTypeCombination({descA->mType, descB->mType}, typeScalar))
    {
        auto errorCode = HIPTENSOR_STATUS_NOT_SUPPORTED;
        snprintf(msg,
                 sizeof(msg),
                 "Unsupported Data Type Error : The combination of data types for input tensors A, "
                 "and B is not supported. "
                 "See the link for details "
                 "https://rocm.docs.amd.com/projects/hipTensor/en/latest/api-reference/"
                 "api-reference.html "
                 "(%s)",
                 hiptensorGetErrorString(errorCode));
        logger->logError("hiptensorPermute", msg);
        return errorCode;
    }

    double alphaD{};
    if(alpha != nullptr)
    {
        alphaD = hiptensor::readVal<double>(alpha, hiptensor::convertToComputeType(typeScalar));
    }

    if(alphaD == 0.0)
    {
        // A is not read and opA is not applied: B is zero.
        return hiptensor::elementwiseZeroScales("hiptensorPermute",
                                                {{descA, modeA, A, opDes->mOpA, alphaD}},
                                                {},
                                                *descB,
                                                modeB,
                                                B,
                                                cfg);
    }

    auto trial = autotuneMgr->setAutotune<hiptensor::ElementwiseSolution>(
        hiptensor::AutotuneOps::Autotune_Permutation, handle, plan);

    auto querySolutions = [&]() {
        auto& instances = hiptensor::ElementwiseSolutionInstances::instance();
        return instances->query({alphaD},
                                descA->mLengths,
                                {descA->mType},
                                {descB->mType},
                                {{modeA, modeA + descA->mLengths.size()}},
                                {{modeB, modeB + descB->mLengths.size()}},
                                {plan->mOpDesc->mOpA, plan->mOpDesc->mOpB},
                                hiptensor::ElementwiseExecutionSpaceType_t::DEVICE);
    };

    std::vector<hiptensor::ElementwiseSolution*> solutions;
    // Use the trial's solution: another thread sharing this plan may update the plan's.
    auto* planSolution = trial.solution();
    if(planSolution != nullptr)
        solutions.push_back(planSolution);
    else
        solutions = querySolutions();

    for(std::size_t i = 0; i < solutions.size(); i++)
    {
        auto* pSolution = solutions[i];
        auto args
            = pSolution->makeArgs({alphaD},
                                  {descA->mLengths},
                                  {descA->mStrides},
                                  {std::vector<int32_t>(modeA, modeA + descA->mLengths.size())},
                                  {descB->mLengths},
                                  {descB->mStrides},
                                  {std::vector<int32_t>(modeB, modeB + descB->mLengths.size())},
                                  {plan->mOpDesc->mOpA},
                                  {A},
                                  {B});

        if(args.mValid)
        {
            float time = 0.0f;
            // Perform permutation with LOG_LEVEL_PERF_TRACE
            if(logger->getLogMask() & HIPTENSOR_LOG_LEVEL_PERF_TRACE)
            {
                time = pSolution->run(args, toStreamConfig(timedLaunch(cfg)));
                if(time < 0)
                {
                    return HIPTENSOR_STATUS_CK_ERROR;
                }

                auto flops = std::size_t(2) * args.mSize;
                auto bytes = (hiptensor::hiptensorDataTypeSize(descA->mType)
                              + hiptensor::hiptensorDataTypeSize(descB->mType))
                             * args.mSize;

                hiptensor::PerfMetrics metrics = {
                    pSolution->uid(), // id
                    pSolution->kernelName(), // name
                    time, // avg time
                    static_cast<float>(flops) / static_cast<float>(1.E9) / time, // tflops
                    static_cast<float>(bytes) / static_cast<float>(1.E6) / time // BW
                };

                // log perf metrics (not name/id)
                snprintf(msg,
                         sizeof(msg),
                         "KernelId: %zu KernelName: %s, %0.3f ms, %0.3f TFlops/s, %0.3f GB/s",
                         metrics.mKernelUid,
                         metrics.mKernelName.c_str(),
                         metrics.mAvgTimeMs,
                         metrics.mTflops,
                         metrics.mBandwidth);
                logger->logPerformanceTrace("hiptensorPermute", msg);
            }
            // Perform permutation without timing
            else
            {
                time = pSolution->run(args, toStreamConfig(cfg));
                if(time < 0)
                {
                    return HIPTENSOR_STATUS_CK_ERROR;
                }
            }

            plan->mPref->mSolution.store(pSolution);
            trial.save(pSolution, time);

            return HIPTENSOR_STATUS_SUCCESS;
        }

        // The plan's solution may not fit this call: the pass-through kernel kept from a call
        // with alpha 1 cannot scale. Fall back to the kernels selected for this call.
        if(planSolution != nullptr && i == 0)
        {
            auto more = querySolutions();
            solutions.insert(solutions.end(), more.begin(), more.end());
        }
    }

    auto errorCode = HIPTENSOR_STATUS_INTERNAL_ERROR;
    snprintf(msg,
             sizeof(msg),
             "Selected kernel is unable to solve the problem (%s)",
             hiptensorGetErrorString(errorCode));
    logger->logError("hiptensorPermute", msg);
    return errorCode;
}
