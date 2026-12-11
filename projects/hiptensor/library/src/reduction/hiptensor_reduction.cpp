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
#include <algorithm>
#include <set>
#include <unordered_set>
#include <vector>

#include <hiptensor/hiptensor.h>

#include <hiptensor/hiptensor.h>

#include "backends/ck/ck_backend.hpp"
#include "backends/common/registry.hpp"
#include "handle.hpp"
#include "hip_device.hpp"
#include "logger.hpp"

#include "ck_tensor_limits.hpp"
#include "elementwise/elementwise_type_support.hpp"
#include "reduction_epilogue.hpp"
#include "reduction_solution.hpp"
#include "reduction_solution_instances.hpp"
#include "reduction_solution_registry.hpp"

#include "hiptensor_options.hpp"
#include "plancache_autotune.hpp"

using namespace ck;
using namespace ck::tensor_operation::device;

namespace
{
    // Whether the reduction kernels serve these data types of A, C and D and compute type.
    bool isSupportedReductionTypes(hiptensorDataType_t          typeA,
                                   hiptensorDataType_t          typeC,
                                   hiptensorDataType_t          typeD,
                                   hiptensorComputeDescriptor_t typeCompute)
    {
        const hiptensor::Hash            hashGenerator;
        const std::unordered_set<size_t> supportedTypes = {
            hashGenerator(
                HIPTENSOR_R_16F, HIPTENSOR_R_16F, HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_16F),
            hashGenerator(
                HIPTENSOR_R_16F, HIPTENSOR_R_16F, HIPTENSOR_R_16F, HIPTENSOR_COMPUTE_DESC_32F),
            hashGenerator(
                HIPTENSOR_R_16BF, HIPTENSOR_R_16BF, HIPTENSOR_R_16BF, HIPTENSOR_COMPUTE_DESC_16BF),
            hashGenerator(
                HIPTENSOR_R_16BF, HIPTENSOR_R_16BF, HIPTENSOR_R_16BF, HIPTENSOR_COMPUTE_DESC_32F),
            hashGenerator(
                HIPTENSOR_R_32F, HIPTENSOR_R_32F, HIPTENSOR_R_32F, HIPTENSOR_COMPUTE_DESC_32F),
            hashGenerator(
                HIPTENSOR_R_64F, HIPTENSOR_R_64F, HIPTENSOR_R_64F, HIPTENSOR_COMPUTE_DESC_64F),
        };

        return supportedTypes.find(hashGenerator(typeA, typeC, typeD, typeCompute))
               != supportedTypes.end();
    }

    hiptensorStatus_t checkReductionInputData(const hiptensorHandle_t           handle,
                                              const void*                       alpha,
                                              const void*                       A,
                                              const hiptensorTensorDescriptor_t descA,
                                              const int32_t*                    modeA,
                                              const void*                       beta,
                                              const void*                       C,
                                              const hiptensorTensorDescriptor_t descC,
                                              const int32_t*                    modeC,
                                              void*                             D,
                                              const hiptensorTensorDescriptor_t descD,
                                              const int32_t*                    modeD,
                                              hiptensorOperator_t               opReduce,
                                              hiptensorComputeDescriptor_t      typeCompute,
                                              void*                             workspace,
                                              uint64_t                          workspaceSize)
    {
        // Log API access
        using hiptensor::Logger;
        auto& logger = Logger::instance();
        char  msg[2048];

        hiptensorStatus_t checkResult = HIPTENSOR_STATUS_SUCCESS;
        CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, handle);
        CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, alpha);
        CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, A);
        CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descA);
        if(descA != nullptr)
        {
            // modeA is nullptr if A has rank 0
            CheckApiModes(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descA, modeA);
        }
        CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, beta);
        CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, C);
        CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descC);
        CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, D);
        CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, descD);
        if(descD->mLengths.size() != 0)
        {
            // modeC and modeD are nullptr if rank of output is 0
            CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, modeC);
            CheckApiParams(checkResult, *logger, HIPTENSOR_STATUS_NOT_INITIALIZED, modeD);
        }
        // hipTensor does not use `workspace`. Do not check `workspace`.

        if(checkResult != HIPTENSOR_STATUS_SUCCESS)
        {
            return checkResult;
        }

        checkResult = hiptensor::checkHandleDevice(handle, "hiptensorReduce");
        if(checkResult != HIPTENSOR_STATUS_SUCCESS)
        {
            return checkResult;
        }

        if(!isSupportedReductionTypes(descA->mType, descC->mType, descD->mType, typeCompute))
        {
            auto errorCode = HIPTENSOR_STATUS_NOT_SUPPORTED;
            snprintf(msg,
                     sizeof(msg),
                     "Unsupported Data Type Error : The combination of data types of A, C and D "
                     "and compute type is not supported. (%s)",
                     hiptensorGetErrorString(errorCode));
            logger->logError("hiptensorReduce", msg);
            return errorCode;
        }

        auto modeSetA = std::set<int32_t>(modeA, modeA + descA->mLengths.size());
        auto modeSetC = std::set<int32_t>(modeC, modeC + descC->mLengths.size());

        auto compareDescCD = [](auto&& left, auto&& right) {
            auto copyLeft = left;
            copyLeft.mAlignmentRequirement
                = right.mAlignmentRequirement; // compare these 2 desc except mAlignmentRequirement
            return copyLeft == right;
        };

        if(descA->mLengths.size() < descC->mLengths.size() || !compareDescCD(*descC, *descD)
           || !std::includes(
               modeSetA.cbegin(), modeSetA.cend(), modeSetC.cbegin(), modeSetC.cend()))
        {
            auto errorCode = HIPTENSOR_STATUS_NOT_SUPPORTED;
            snprintf(msg,
                     sizeof(msg),
                     "Unsupported Data Error : The descriptor of C and D should be same and "
                     " modes of C should be subset of modes A. (%s)",
                     hiptensorGetErrorString(errorCode));
            logger->logError("hiptensorReduce", msg);
            return errorCode;
        }

        return HIPTENSOR_STATUS_SUCCESS;
    }

    // The strides of `desc`, whose modes are `modes`, along the modes `outModes` of an output
    // with extents `outLengths`. False when `desc` lacks one of the modes or has another extent
    // along it.
    bool stridesAlongModes(hiptensorTensorDescriptor const& desc,
                           int32_t const*                   modes,
                           std::vector<int32_t> const&      outModes,
                           std::vector<std::size_t> const&  outLengths,
                           std::vector<std::size_t>&        strides)
    {
        auto const rank = desc.mLengths.size();
        strides.clear();
        for(std::size_t i = 0; i < outModes.size(); i++)
        {
            auto const pos = static_cast<std::size_t>(
                std::distance(modes, std::find(modes, modes + rank, outModes[i])));
            if(pos == rank || i >= outLengths.size() || desc.mLengths[pos] != outLengths[i])
            {
                return false;
            }
            strides.push_back(desc.mStrides[pos]);
        }
        return true;
    }
}

// Checks, when a reduction plan is created (or its workspace estimated), that the CK path can run
// it. A reduction whose output keeps every mode of A runs on the reduction epilogue kernel, which
// addresses outputs of at most hiptensor::kReductionEpilogueMaxRank modes.
hiptensorStatus_t reductionKeepAllModesCheckPlan(const hiptensorOperationDescriptor_t desc,
                                                 char const*                          apiFuncName)
{
    using hiptensor::Logger;
    auto& logger = Logger::instance();
    char  msg[256];

    if(desc == nullptr || desc->mDescA == nullptr || desc->mDescC == nullptr
       || desc->mDescD == nullptr)
    {
        auto errorCode = HIPTENSOR_STATUS_NOT_INITIALIZED;
        snprintf(msg,
                 sizeof(msg),
                 "Initialization Error : the reduction or one of its tensors is nullptr (%s)",
                 hiptensorGetErrorString(errorCode));
        logger->logError(apiFuncName, msg);
        return errorCode;
    }

    auto const rankA = desc->mDescA->mLengths.size();
    auto const rankD = desc->mDescD->mLengths.size();
    if(rankA != rankD)
    {
        return HIPTENSOR_STATUS_SUCCESS;
    }

    if(!isSupportedReductionTypes(
           desc->mDescA->mType, desc->mDescC->mType, desc->mDescD->mType, desc->mDescCompute))
    {
        auto errorCode = HIPTENSOR_STATUS_NOT_SUPPORTED;
        snprintf(msg,
                 sizeof(msg),
                 "The combination of data types of A, C and D and compute type is not supported "
                 "(%s)",
                 hiptensorGetErrorString(errorCode));
        logger->logError(apiFuncName, msg);
        return errorCode;
    }

    if(rankD > hiptensor::kReductionEpilogueMaxRank)
    {
        auto errorCode = HIPTENSOR_STATUS_NOT_SUPPORTED;
        snprintf(msg,
                 sizeof(msg),
                 "A reduction whose output keeps all %zu modes of A is supported up to rank %zu "
                 "(%s)",
                 rankD,
                 hiptensor::kReductionEpilogueMaxRank,
                 hiptensorGetErrorString(errorCode));
        logger->logError(apiFuncName, msg);
        return errorCode;
    }
    return HIPTENSOR_STATUS_SUCCESS;
}

hiptensorStatus_t hiptensorReduce(const hiptensorHandle_t handle,
                                  const hiptensorPlan_t   plan,
                                  const void*             alpha,
                                  const void*             A,
                                  const void*             beta,
                                  const void*             C,
                                  void*                   D,
                                  void*                   workspace,
                                  uint64_t                workspaceSize,
                                  hipStream_t             stream)
{
    hiptensor::backend::LaunchConfig cfg;
    cfg.stream = stream;

    // Plans run on the backend selected when they were created.
    if(handle == nullptr || plan == nullptr || plan->mBackend == nullptr)
    {
        return hiptensor::ckbackend::reduce(
            handle, plan, alpha, A, beta, C, D, workspace, workspaceSize, cfg);
    }

    hiptensor::backend::Scalars scalars;
    scalars.alpha = alpha;
    scalars.beta  = beta;

    hiptensor::backend::Buffers buffers;
    buffers.A   = A;
    buffers.C   = C;
    buffers.out = D;

    return hiptensor::backend::executePlan("hiptensorReduce",
                                           hiptensor::backend::OpKind::Reduction,
                                           handle,
                                           plan,
                                           scalars,
                                           buffers,
                                           workspace,
                                           workspaceSize,
                                           cfg);
}

hiptensorStatus_t hiptensor::ckbackend::reduce(hiptensorHandle_t            handle,
                                               hiptensorPlan_t              plan,
                                               void const*                  alpha,
                                               void const*                  A,
                                               void const*                  beta,
                                               void const*                  C,
                                               void*                        D,
                                               void*                        workspace,
                                               uint64_t                     workspaceSize,
                                               backend::LaunchConfig const& cfg)
{
    hipStream_t const stream = cfg.stream;

    using hiptensor::Logger;
    auto& logger = Logger::instance();

    using hiptensor::PlancacheAutotuneMgr;
    auto& autotuneMgr = PlancacheAutotuneMgr::instance();

    hiptensorOperationDescriptor_t    opDes       = plan->mOpDesc;
    const hiptensorTensorDescriptor_t descA       = opDes->mDescA;
    const int32_t*                    modeA       = opDes->mModeA.data();
    const hiptensorTensorDescriptor_t descC       = opDes->mDescC;
    const int32_t*                    modeC       = opDes->mModeC.data();
    const hiptensorTensorDescriptor_t descD       = opDes->mDescD;
    const int32_t*                    modeD       = opDes->mModeD.data();
    hiptensorOperator_t               opA         = opDes->mOpA;
    hiptensorOperator_t               opC         = opDes->mOpC;
    hiptensorOperator_t               opReduce    = opDes->mOpAC;
    hiptensorComputeDescriptor_t      typeCompute = opDes->mDescCompute;

    char msg[2048];
    snprintf(msg,
             sizeof(msg),
             "hiptensorReduce: handle=%p, alpha=%p, A=%p, descA=%p, modeA=%p, beta=%p, C=%p, "
             "descC=%p, modeC=%p, D=%p, descD=%p, modeD=%p, opReduce=%s, typeCompute=%s, "
             "workspace=%p, workspaceSize=%llu, stream=%p",
             handle,
             alpha,
             A,
             descA,
             modeA,
             beta,
             C,
             descC,
             modeC,
             D,
             descD,
             modeD,
             hiptensor::opTypeToString(opReduce).c_str(),
             hiptensor::computeTypeToString(typeCompute).c_str(),
             workspace,
             static_cast<unsigned long long>(workspaceSize),
             stream);

    logger->logAPITrace("hiptensorReduce", msg);

    if(auto errorCode = checkReductionInputData(handle,
                                                alpha,
                                                A,
                                                descA,
                                                modeA,
                                                beta,
                                                C,
                                                descC,
                                                modeC,
                                                D,
                                                descD,
                                                modeD,
                                                opReduce,
                                                typeCompute,
                                                workspace,
                                                workspaceSize);
       errorCode != HIPTENSOR_STATUS_SUCCESS)
    {
        return errorCode;
    }

    if(descA->mLengths.size() == descD->mLengths.size())
    {
        // The output keeps every mode of A, so there is nothing to reduce and opReduce does not
        // apply: D = alpha * opA(A) + beta * opC(C), element by element, along D's modes.
        std::vector<int32_t> const modesD(modeD, modeD + descD->mLengths.size());
        std::vector<std::size_t>   stridesA;
        std::vector<std::size_t>   stridesC;
        if(!stridesAlongModes(*descA, modeA, modesD, descD->mLengths, stridesA)
           || !stridesAlongModes(*descC, modeC, modesD, descD->mLengths, stridesC))
        {
            auto errorCode = HIPTENSOR_STATUS_INVALID_VALUE;
            snprintf(msg,
                     sizeof(msg),
                     "Invalid Argument Error : A and C must carry every mode of D with D's "
                     "extents (%s)",
                     hiptensorGetErrorString(errorCode));
            logger->logError("hiptensorReduce", msg);
            return errorCode;
        }

        auto const alphaValue = hiptensor::readVal<double>(alpha, typeCompute);
        auto const betaValue  = hiptensor::readVal<double>(beta, typeCompute);

        // The elementwise binary kernels compute D = alpha * opA(A) + beta * opC(C) for ranks 2
        // to 6, faster than the epilogue when the output's modes are not in A's order. They read
        // both inputs, so the epilogue computes the reductions with a zero scale (it doesn't read
        // the input the scale multiplies), those of other ranks, and those the elementwise kernels
        // don't serve: types they don't take, and f64 tensors beyond their limit for inputs laid
        // out differently from the output (see ck_tensor_limits.hpp).
        auto const rank = descD->mLengths.size();
        if(rank >= 2 && rank <= 6 && alphaValue != 0.0 && betaValue != 0.0
           && hiptensor::isSupportedElementwiseTypeCombination(
               {descA->mType, descC->mType, descD->mType}, opDes->mScalarType))
        {
            // The operation as the elementwise kernels run it: the inputs are added. The plan's
            // own descriptor keeps opReduce.
            hiptensorOperationDescriptor elementwiseOp = *opDes;
            elementwiseOp.mOpAC                        = HIPTENSOR_OP_ADD;

            auto limitsOp           = elementwiseOp;
            limitsOp.mOperationType = HIPTENSOR_ELEMENTWISE_BINARY;
            if(!hiptensor::exceedsCkTensorLimits(limitsOp))
            {
                hiptensorPlan elementwisePlan{};
                elementwisePlan.mRequiredWorkspace = plan->mRequiredWorkspace;
                elementwisePlan.mOpDesc            = &elementwiseOp;
                elementwisePlan.mPref              = plan->mPref;
                return elementwiseBinary(handle, &elementwisePlan, alpha, A, beta, C, D, cfg);
            }
        }

        auto const launch = [&]() {
            return hiptensor::reductionEpilogue(descD->mType,
                                                descD->mLengths,
                                                descD->mStrides,
                                                D,
                                                stridesA,
                                                A,
                                                opA,
                                                alphaValue,
                                                stridesC,
                                                C,
                                                opC,
                                                betaValue,
                                                stream);
        };

        // With LOG_LEVEL_PERF_TRACE, the launch is timed once: running it again would read a D
        // that it already wrote when C is D.
        hiptensorStatus_t errorCode = HIPTENSOR_STATUS_SUCCESS;
        bool              timed     = false;
        float             timeMs    = 0.0f;
        if(logger->getLogMask() & HIPTENSOR_LOG_LEVEL_PERF_TRACE)
        {
            hipEvent_t start = nullptr;
            hipEvent_t stop  = nullptr;
            timed = hipEventCreate(&start) == hipSuccess && hipEventCreate(&stop) == hipSuccess
                    && hipEventRecord(start, stream) == hipSuccess;
            if(!timed)
            {
                // The launch reports the last HIP error: not that of the timer.
                hiptensor::clearHipError();
            }
            errorCode = launch();
            timed     = timed && errorCode == HIPTENSOR_STATUS_SUCCESS
                    && hipEventRecord(stop, stream) == hipSuccess
                    && hipEventSynchronize(stop) == hipSuccess
                    && hipEventElapsedTime(&timeMs, start, stop) == hipSuccess;
            if(!timed)
            {
                // The trace is skipped; the reduction's own status is reported.
                hiptensor::clearHipError();
            }
            if(start != nullptr)
            {
                static_cast<void>(hipEventDestroy(start));
            }
            if(stop != nullptr)
            {
                static_cast<void>(hipEventDestroy(stop));
            }
        }
        else
        {
            errorCode = launch();
        }

        if(errorCode != HIPTENSOR_STATUS_SUCCESS)
        {
            snprintf(msg,
                     sizeof(msg),
                     "The reduction that keeps every mode of A failed (%s)",
                     hiptensorGetErrorString(errorCode));
            logger->logError("hiptensorReduce", msg);
            return errorCode;
        }

        if(timed)
        {
            // D = alpha * opA(A) + beta * opC(C): two multiplications and an addition per
            // element, or one multiplication when beta is 0 and C is not read.
            auto const elements = hiptensor::elementsFromLengths(descD->mLengths);
            auto const readsC   = betaValue != 0.0;
            auto const reads    = readsC ? 2u : 1u;
            auto const bytes
                = elements * (reads + 1u) * hiptensor::hiptensorDataTypeSize(descD->mType);
            auto const flops = std::size_t(readsC ? 3 : 1) * elements;
            // A launch too short for the timer reports no rate.
            auto const perMs = timeMs > 0.0f ? 1.0f / timeMs : 0.0f;
            snprintf(msg,
                     sizeof(msg),
                     "KernelId: %zu KernelName: %s, %0.3f ms, %0.3f TFlops/s, %0.3f GB/s",
                     std::size_t(0),
                     "reduction_epilogue",
                     timeMs,
                     static_cast<float>(flops) / static_cast<float>(1.E9) * perMs,
                     static_cast<float>(bytes) / static_cast<float>(1.E6) * perMs);
            logger->logPerformanceTrace("hiptensorReduce", msg);
        }
        return HIPTENSOR_STATUS_SUCCESS;
    }

    auto& instances = hiptensor::ReductionSolutionInstances::instance();
    if(instances->solutionCount() == 0)
    {
        auto errorCode = HIPTENSOR_STATUS_INTERNAL_ERROR;
        snprintf(msg,
                 sizeof(msg),
                 "Internal Error : ReductionSolutionInstances is empty (%s)",
                 hiptensorGetErrorString(errorCode));
        logger->logError("hiptensorReduce", msg);
        return errorCode;
    }

    int  rankA        = descA->mLengths.size();
    int  numReduceDim = descA->mLengths.size() - descD->mLengths.size();
    auto ADataType    = descA->mType;
    auto DDataType    = descD->mType;

    auto internalTypeCompute = typeCompute;
    if(typeCompute == HIPTENSOR_COMPUTE_DESC_16F || typeCompute == HIPTENSOR_COMPUTE_DESC_16BF)
    {
        // CK does not support f16 or bf16 as compute type
        internalTypeCompute = HIPTENSOR_COMPUTE_DESC_32F;
    }

    auto trial = autotuneMgr->setAutotune<hiptensor::ReductionSolution>(
        hiptensor::AutotuneOps::Autotune_Redution, handle, plan);

    std::vector<hiptensor::ReductionSolution*> solutions;
    // Use the trial's solution: another thread sharing this plan may update the plan's.
    if(auto* planSolution = trial.solution())
        solutions.push_back(planSolution);
    else
    {
        // Query reduction solutions for the correct reduction operation and type
        auto solutionQ = instances->querySolutions(ADataType,
                                                   internalTypeCompute,
                                                   DDataType,
                                                   rankA,
                                                   numReduceDim,
                                                   opReduce,
                                                   true, // @TODO hardcode
                                                   false); // @TODO hardcode

        if(solutionQ.solutionCount() == 0)
        {
            auto errorCode = HIPTENSOR_STATUS_INTERNAL_ERROR;
            snprintf(msg,
                     sizeof(msg),
                     "Internal Error : querySolutions returns 0 kernel. (%s)",
                     hiptensorGetErrorString(errorCode));
            logger->logError("hiptensorReduce", msg);
            return errorCode;
        }

        for(auto [_, pSolution] : solutionQ.solutions())
            solutions.push_back(pSolution);
    }

    double alphaValue;
    if(alpha != nullptr)
    {
        alphaValue = hiptensor::readVal<double>(alpha, typeCompute);
    }
    double betaValue;
    if(beta != nullptr)
    {
        betaValue = hiptensor::readVal<double>(beta, typeCompute);
    }

    // CK requires all the modes of the reduced tensors (C/D) to be sorted according to the
    // non-reduced tensor mode (modeA).
    //
    // By permuting the reduced tensor modes and their lengths, if the strides are permuted
    // following the same order, then it's possible to satisfy CK's requirement without
    // physically permuting the data.
    //
    // For example:
    //  - A lengths are [3, 5, 8], C/D modes are [2, 1].
    //  - CK requires sorted modes as [1, 2] for C/D, and the respective lengths [5, 8].
    //  - Strides of output are generated in this way:
    //    - output dims are [2, 1]
    //      => corresponding lengths are [8(2), 5(1)]
    //      => strides are [5(2), 1(1)]
    //      => permuted strides are [1(1), 5(2)]
    //
    // The code below implements this logic.
    hiptensorTensorDescriptor sortedDescC    = *descC;
    std::vector<int>          sortingIndices = {};

    auto sortStatus = hiptensor::getSortingIndices(
        modeA, descA->mLengths.size(), modeC, sortedDescC.mLengths.size(), sortingIndices);
    if(sortStatus == HIPTENSOR_STATUS_SUCCESS)
    {
        sortStatus = hiptensor::applySortingIndices(sortingIndices, sortedDescC.mLengths);
    }
    if(sortStatus == HIPTENSOR_STATUS_SUCCESS)
    {
        sortStatus = hiptensor::applySortingIndices(sortingIndices, sortedDescC.mStrides);
    }
    if(sortStatus != HIPTENSOR_STATUS_SUCCESS)
    {
        snprintf(msg,
                 sizeof(msg),
                 "Invalid Argument Error : Failed to sort the modes of C and D by the modes of "
                 "A (%s)",
                 hiptensorGetErrorString(sortStatus));
        logger->logError("hiptensorReduce", msg);
        return sortStatus;
    }

    if(C && C != D)
    {
        // CK API can only process $D = alpha * reduce(A) + beta * D$
        // Need to copy C to D if C != D, on the caller's stream so that the kernel reads it
        auto hipStatus = hipMemcpyAsync(D,
                                        C,
                                        hiptensor::elementsFromLengths(descC->mLengths)
                                            * hiptensor::hiptensorDataTypeSize(descC->mType),
                                        hipMemcpyDeviceToDevice,
                                        stream);
        if(hipStatus != hipSuccess)
        {
            hiptensor::clearHipError();
            auto errorCode = HIPTENSOR_STATUS_HIP_ERROR;
            snprintf(msg,
                     sizeof(msg),
                     "Copy of C to D failed: %s (%s)",
                     hipGetErrorString(hipStatus),
                     hiptensorGetErrorString(errorCode));
            logger->logError("hiptensorReduce", msg);
            return errorCode;
        }
    }

    for(auto pSolution : solutions)
    {
        // Perform reduction with timing if LOG_LEVEL_PERF_TRACE
        auto streamConfig = toStreamConfig(
            (logger->getLogMask() & HIPTENSOR_LOG_LEVEL_PERF_TRACE) ? timedLaunch(cfg) : cfg);
        hiptensor::ReductionMetrics problemMetrics;
        auto [isSupported, time] = (*pSolution)(descA->mLengths,
                                                descA->mStrides,
                                                {modeA, modeA + descA->mLengths.size()},
                                                sortedDescC.mLengths,
                                                sortedDescC.mStrides,
                                                {modeC, modeC + sortedDescC.mLengths.size()},
                                                opA,
                                                opC,
                                                alphaValue,
                                                betaValue,
                                                A,
                                                D,
                                                opReduce,
                                                streamConfig,
                                                &problemMetrics);
        if(isSupported)
        {
            if(time < 0)
            {
                return HIPTENSOR_STATUS_CK_ERROR;
            }
            if(logger->getLogMask() & HIPTENSOR_LOG_LEVEL_PERF_TRACE)
            {
                auto flops = std::size_t(2) * problemMetrics.mElements;
                auto bytes = problemMetrics.mBytes;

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
                logger->logPerformanceTrace("hiptensorReduce", msg);
            }

            plan->mPref->mSolution.store(pSolution);
            trial.save(pSolution, time);

            return HIPTENSOR_STATUS_SUCCESS;
        }
    }

    auto errorCode = HIPTENSOR_STATUS_INTERNAL_ERROR;
    snprintf(msg,
             sizeof(msg),
             "No kernel is able to solve the problem (%s)",
             hiptensorGetErrorString(errorCode));
    logger->logError("hiptensorReduce", msg);
    return errorCode;
}
