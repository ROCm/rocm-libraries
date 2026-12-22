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

#include <algorithm>
#include <cstdint>
#include <cstdio>

#include <hip/hip_runtime.h>
#include <hiptensor/hiptensor.h>

#include "elementwise_zero_scales.hpp"
#include "hip_device.hpp"
#include "hiptensor_ck_types.hpp"
#include "logger.hpp"
#include "util.hpp"

namespace hiptensor
{
    namespace
    {
        constexpr std::size_t kMaxInputs = 3;

        // D's extents and strides, and each input's strides along D's modes (0 along a mode the
        // input lacks, or for an input that is not read).
        struct ZeroScalesLayout
        {
            int32_t rank;
            int64_t lengths[kElementwiseZeroScalesMaxRank];
            int64_t stridesD[kElementwiseZeroScalesMaxRank];
            int64_t stridesIn[kMaxInputs][kElementwiseZeroScalesMaxRank];
        };

        // The inputs, their unary operators and scaling factors, and the binary operators that
        // combine their terms: {opAC} for two inputs, {opAB, opABC} for three.
        template <typename T, typename ScaleT>
        struct ZeroScalesInputs
        {
            T const*            data[kMaxInputs];
            hiptensorOperator_t ops[kMaxInputs];
            ScaleT              scales[kMaxInputs];
            hiptensorOperator_t binaryOps[kMaxInputs - 1];
        };

        template <typename T, typename ScaleOp, typename ScaleT, int NumInputs>
        __global__ void elementwiseZeroScalesKernel(T*                          D,
                                                    ZeroScalesInputs<T, ScaleT> inputs,
                                                    ZeroScalesLayout            layout,
                                                    int64_t                     count)
        {
            using ck::tensor_operation::element_wise::HiptensorBinaryOp;
            using ck::tensor_operation::element_wise::HiptensorUnaryOp;
            // The term of an input as the Composable Kernel elementwise kernels compute it:
            // the unary operator, then the scaling, each rounded to T.
            using TermOp
                = ck::tensor_operation::element_wise::UnaryCombinedOp<HiptensorUnaryOp, ScaleOp>;

            for(int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
                i += int64_t(gridDim.x) * blockDim.x)
            {
                // The first mode varies fastest; any order visits every element once.
                int64_t rest = i, offsetD = 0;
                int64_t offsets[NumInputs] = {};
                for(int32_t d = 0; d < layout.rank; d++)
                {
                    int64_t index = rest % layout.lengths[d];
                    rest /= layout.lengths[d];
                    offsetD += index * layout.stridesD[d];
                    for(int k = 0; k < NumInputs; k++)
                    {
                        offsets[k] += index * layout.stridesIn[k][d];
                    }
                }

                // An input whose scaling factor is zero is not read and its operator is not
                // applied: its term is zero.
                T terms[NumInputs];
                for(int k = 0; k < NumInputs; k++)
                {
                    terms[k] = ck::type_convert<T>(0.0f);
                    if(inputs.scales[k] != ScaleT(0))
                    {
                        TermOp{HiptensorUnaryOp{inputs.ops[k]},
                               ScaleOp{inputs.scales[k]}}(terms[k], inputs.data[k][offsets[k]]);
                    }
                }

                T result = terms[0];
                if constexpr(NumInputs >= 2)
                {
                    HiptensorBinaryOp{inputs.binaryOps[0]}(result, terms[0], terms[1]);
                }
                if constexpr(NumInputs == 3)
                {
                    HiptensorBinaryOp{inputs.binaryOps[1]}(result, result, terms[2]);
                }
                D[offsetD] = result;
            }
        }

        template <typename T, typename ScaleOp, typename ScaleT, int NumInputs>
        hiptensorStatus_t launchKernel(void*                                          D,
                                       std::vector<ElementwiseZeroScalesInput> const& inputs,
                                       std::vector<hiptensorOperator_t> const&        binaryOps,
                                       ZeroScalesLayout const&                        layout,
                                       int64_t                                        count,
                                       hipStream_t                                    stream)
        {
            ZeroScalesInputs<T, ScaleT> args{};
            for(int k = 0; k < NumInputs; k++)
            {
                args.data[k]   = static_cast<T const*>(inputs[k].data);
                args.ops[k]    = inputs[k].op;
                args.scales[k] = static_cast<ScaleT>(inputs[k].scale);
            }
            for(std::size_t k = 0; k < binaryOps.size(); k++)
            {
                args.binaryOps[k] = binaryOps[k];
            }

            constexpr int64_t blockSize = 256;
            constexpr int64_t maxBlocks = int64_t(1) << 20;
            auto const        blocks    = std::max<int64_t>(
                1, std::min<int64_t>((count + blockSize - 1) / blockSize, maxBlocks));

            elementwiseZeroScalesKernel<T, ScaleOp, ScaleT, NumInputs>
                <<<dim3(static_cast<uint32_t>(blocks)), dim3(blockSize), 0, stream>>>(
                    static_cast<T*>(D), args, layout, count);
            // Reading the error also clears it, so a later launch does not report it again.
            if(hipGetLastError() != hipSuccess)
            {
                return HIPTENSOR_STATUS_HIP_ERROR;
            }
            return HIPTENSOR_STATUS_SUCCESS;
        }

        // The scaling operator and the type of its factor are those of the Composable Kernel
        // elementwise instances of the data type T.
        template <typename T, typename ScaleOp, typename ScaleT>
        hiptensorStatus_t launchInputs(void*                                          D,
                                       std::vector<ElementwiseZeroScalesInput> const& inputs,
                                       std::vector<hiptensorOperator_t> const&        binaryOps,
                                       ZeroScalesLayout const&                        layout,
                                       int64_t                                        count,
                                       hipStream_t                                    stream)
        {
            switch(inputs.size())
            {
            case 1:
                return launchKernel<T, ScaleOp, ScaleT, 1>(
                    D, inputs, binaryOps, layout, count, stream);
            case 2:
                return launchKernel<T, ScaleOp, ScaleT, 2>(
                    D, inputs, binaryOps, layout, count, stream);
            case 3:
                return launchKernel<T, ScaleOp, ScaleT, 3>(
                    D, inputs, binaryOps, layout, count, stream);
            default:
                return HIPTENSOR_STATUS_NOT_SUPPORTED;
            }
        }

        hiptensorStatus_t launchTyped(hiptensorDataType_t                            type,
                                      void*                                          D,
                                      std::vector<ElementwiseZeroScalesInput> const& inputs,
                                      std::vector<hiptensorOperator_t> const&        binaryOps,
                                      ZeroScalesLayout const&                        layout,
                                      int64_t                                        count,
                                      hipStream_t                                    stream)
        {
            switch(type)
            {
            case HIPTENSOR_R_16F:
                return launchInputs<ck::half_t, CkScale, float>(
                    D, inputs, binaryOps, layout, count, stream);
            case HIPTENSOR_R_16BF:
                return launchInputs<ck::bhalf_t, CkScale, float>(
                    D, inputs, binaryOps, layout, count, stream);
            case HIPTENSOR_R_32F:
                return launchInputs<float, CkScale, float>(
                    D, inputs, binaryOps, layout, count, stream);
            case HIPTENSOR_R_64F:
                return launchInputs<double, CkScaleF64, double>(
                    D, inputs, binaryOps, layout, count, stream);
            default:
                return HIPTENSOR_STATUS_NOT_SUPPORTED;
            }
        }
    } // namespace

    hiptensorStatus_t elementwiseZeroScales(char const* apiFuncName,
                                            std::vector<ElementwiseZeroScalesInput> const& inputs,
                                            std::vector<hiptensorOperator_t> const& binaryOps,
                                            hiptensorTensorDescriptor const&        descD,
                                            int32_t const*                          modeD,
                                            void*                                   D,
                                            backend::LaunchConfig const&            cfg)
    {
        auto& logger = Logger::instance();
        char  msg[256];

        auto const rank      = descD.mLengths.size();
        bool       supported = !inputs.empty() && inputs.size() <= kMaxInputs
                         && binaryOps.size() + 1 == inputs.size()
                         && rank <= kElementwiseZeroScalesMaxRank && descD.mStrides.size() == rank;

        ZeroScalesLayout layout{};
        layout.rank   = static_cast<int32_t>(rank);
        int64_t count = 1;
        if(supported)
        {
            for(std::size_t d = 0; d < rank; d++)
            {
                layout.lengths[d]  = static_cast<int64_t>(descD.mLengths[d]);
                layout.stridesD[d] = static_cast<int64_t>(descD.mStrides[d]);
                count *= layout.lengths[d];
            }

            // The inputs are indexed along D's modes, as the Composable Kernel elementwise
            // kernels index them. An input that is not read keeps strides 0.
            std::vector<int32_t> const modesD(modeD, modeD + rank);
            for(std::size_t k = 0; supported && k < inputs.size(); k++)
            {
                if(inputs[k].scale == 0.0)
                {
                    continue;
                }
                auto const& desc    = *inputs[k].desc;
                auto const  strides = alignStridesToModes(
                    modesD,
                    std::vector<int32_t>(inputs[k].modes, inputs[k].modes + desc.mLengths.size()),
                    desc.mStrides);
                supported = strides.size() == rank;
                for(std::size_t d = 0; supported && d < rank; d++)
                {
                    layout.stridesIn[k][d] = static_cast<int64_t>(strides[d]);
                }
            }
        }
        if(!supported)
        {
            auto errorCode = HIPTENSOR_STATUS_NOT_SUPPORTED;
            snprintf(msg,
                     sizeof(msg),
                     "The elementwise kernel for zero scaling factors does not support an output "
                     "of rank %zu with these tensors (%s)",
                     rank,
                     hiptensorGetErrorString(errorCode));
            logger->logError(apiFuncName, msg);
            return errorCode;
        }

        auto const run = [&]() {
            return launchTyped(descD.mType, D, inputs, binaryOps, layout, count, cfg.stream);
        };

        // With LOG_LEVEL_PERF_TRACE, the launch is timed once: running it again would read a D
        // that it already wrote when an input is D.
        hiptensorStatus_t errorCode = HIPTENSOR_STATUS_SUCCESS;
        bool              timed     = false;
        float             timeMs    = 0.0f;
        if(logger->getLogMask() & HIPTENSOR_LOG_LEVEL_PERF_TRACE)
        {
            hipEvent_t start = nullptr;
            hipEvent_t stop  = nullptr;
            timed = hipEventCreate(&start) == hipSuccess && hipEventCreate(&stop) == hipSuccess
                    && hipEventRecord(start, cfg.stream) == hipSuccess;
            if(!timed)
            {
                // The launch reports the last HIP error: not that of the timer.
                clearHipError();
            }
            errorCode = run();
            timed     = timed && errorCode == HIPTENSOR_STATUS_SUCCESS
                    && hipEventRecord(stop, cfg.stream) == hipSuccess
                    && hipEventSynchronize(stop) == hipSuccess
                    && hipEventElapsedTime(&timeMs, start, stop) == hipSuccess;
            if(!timed)
            {
                // The trace is skipped; the operation's own status is reported.
                clearHipError();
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
            errorCode = run();
        }

        if(errorCode != HIPTENSOR_STATUS_SUCCESS)
        {
            snprintf(msg,
                     sizeof(msg),
                     "The elementwise kernel for zero scaling factors failed (%s)",
                     hiptensorGetErrorString(errorCode));
            logger->logError(apiFuncName, msg);
            return errorCode;
        }

        if(timed)
        {
            // An operator and a scaling per input read, and a binary operator per pair of
            // terms, per element.
            auto const reads    = static_cast<std::size_t>(std::count_if(
                inputs.begin(), inputs.end(), [](auto const& in) { return in.scale != 0.0; }));
            auto const elements = static_cast<std::size_t>(count);
            auto const bytes    = elements * (reads + 1u) * hiptensorDataTypeSize(descD.mType);
            auto const flops    = (2u * reads + inputs.size() - 1u) * elements;
            // A launch too short for the timer reports no rate.
            auto const perMs = timeMs > 0.0f ? 1.0f / timeMs : 0.0f;
            snprintf(msg,
                     sizeof(msg),
                     "KernelId: %zu KernelName: %s, %0.3f ms, %0.3f TFlops/s, %0.3f GB/s",
                     std::size_t(0),
                     "elementwise_zero_scales",
                     timeMs,
                     static_cast<float>(flops) / static_cast<float>(1.E9) * perMs,
                     static_cast<float>(bytes) / static_cast<float>(1.E6) * perMs);
            logger->logPerformanceTrace(apiFuncName, msg);
        }
        return HIPTENSOR_STATUS_SUCCESS;
    }
} // namespace hiptensor
