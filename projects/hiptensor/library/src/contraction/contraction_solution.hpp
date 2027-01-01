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

#pragma once

#include <functional>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

// CK includes
#include <ck/library/tensor_operation_instance/gpu/contraction_bilinear.hpp>
#include <ck/library/tensor_operation_instance/gpu/contraction_scale.hpp>
#include <ck/tensor_operation/gpu/device/device_contraction_multiple_d.hpp>
#include <ck/tensor_operation/gpu/element/element_wise_operation.hpp>

#include "device/device_element_wise_operation_complex.hpp"

#include "contraction_meta_traits.hpp"
#include "contraction_solution_params.hpp"
#include "performance.hpp"

namespace hiptensor
{
    // The groups the contraction kernels address the modes of D = A * B in: M, the modes of D
    // that A carries; N, the other modes of D that B carries; K, the modes that A and B both
    // carry. A mode of D that neither input carries is in no group. normalizeTensorModes places
    // the modes in these groups, and the kernels address at most MaxNumDimsM, MaxNumDimsN and
    // MaxNumDimsK modes in them.
    struct ContractionModeGroups
    {
        std::size_t numM = 0;
        std::size_t numN = 0;
        std::size_t numK = 0;

        // Whether the kernels can address the groups: 1 to MaxNumDimsM M modes, 1 to
        // MaxNumDimsN N modes and at most MaxNumDimsK K modes.
        bool fitKernels() const;
    };

    ContractionModeGroups contractionModeGroups(std::vector<int32_t> const& modesA,
                                                std::vector<int32_t> const& modesB,
                                                std::vector<int32_t> const& modesD);

    struct ContractionUnaryOps
    {
        hiptensorOperator_t opA = HIPTENSOR_OP_IDENTITY;
        hiptensorOperator_t opB = HIPTENSOR_OP_IDENTITY;
        hiptensorOperator_t opC = HIPTENSOR_OP_IDENTITY;
    };

    // Problem metrics derived while building the kernel arguments for one call.
    struct ContractionMetrics
    {
        ck::index_t mM             = 0;
        ck::index_t mN             = 0;
        ck::index_t mK             = 0;
        std::size_t mBytes         = 0;
        std::size_t mWorkspaceSize = 0;
    };

    // Kernel arguments for one call, owned by the caller.
    // A ContractionSolution is shared by every plan (and thread) that selects it,
    // so per-call state must never be stored on the solution itself.
    struct ContractionArgs
    {
        std::unique_ptr<ck::tensor_operation::device::BaseArgument> mInvokerArgPtr;
        std::unique_ptr<ck::tensor_operation::device::BaseInvoker>  mInvokerPtr;
        ContractionMetrics                                          mMetrics;
        bool                                                        mValid = false;
    };

    class ContractionSolution
    {
    public:
        // Due to unique_ptr ownership of members,
        // ContractionSolutions should also be considered unique.
        // This means disabling default and copy ctor
        ContractionSolution()                                       = delete;
        ContractionSolution(ContractionSolution const&)             = delete;
        virtual ~ContractionSolution()                              = default;
        ContractionSolution& operator=(ContractionSolution const&)  = delete;
        ContractionSolution(ContractionSolution&& other)            = delete;
        ContractionSolution& operator=(ContractionSolution&& other) = delete;

        // This class is intended to receive DeviceOp kernel pointers from
        // the CK generator and take ownership.
        ContractionSolution(std::unique_ptr<ck::tensor_operation::device::BaseOperator>&& deviceOp,
                            std::unique_ptr<ContractionSolutionParams>&&                  params);

        // Must specialize incoming arg handling.
        // Builds the kernel arguments for one call; mValid is false if this kernel
        // cannot solve the problem.
        virtual ContractionArgs makeArgs(void const*                alpha,
                                         void const*                A,
                                         void const*                B,
                                         void const*                beta,
                                         void const*                D,
                                         void*                      E,
                                         std::vector<std::size_t>   a_ms_ns_lengths,
                                         std::vector<std::size_t>   a_ms_ks_strides,
                                         std::vector<int32_t>       a_ms_ks_modes,
                                         std::vector<std::size_t>   b_ns_ks_lengths,
                                         std::vector<std::size_t>   b_ns_ks_strides,
                                         std::vector<int32_t>       b_ns_ks_modes,
                                         std::vector<std::size_t>   ds_ms_ns_lengths,
                                         std::vector<std::size_t>   ds_ms_ns_strides,
                                         std::vector<int32_t>       ds_ms_ns_modes,
                                         std::vector<std::size_t>   e_ms_ns_lengths,
                                         std::vector<std::size_t>   e_ms_ns_strides,
                                         std::vector<int32_t>       e_ms_ns_modes,
                                         ContractionUnaryOps const& unaryOps,
                                         void*                      workspacePtr) const
            = 0;

        std::tuple<hiptensorStatus_t, float>
            operator()(void const*                alpha,
                       void const*                A,
                       void const*                B,
                       void const*                beta,
                       void const*                D,
                       void*                      E,
                       std::vector<std::size_t>   a_ms_ns_lengths,
                       std::vector<std::size_t>   a_ms_ks_strides,
                       std::vector<int32_t>       a_ms_ks_modes,
                       std::vector<std::size_t>   b_ns_ks_lengths,
                       std::vector<std::size_t>   b_ns_ks_strides,
                       std::vector<int32_t>       b_ns_ks_modes,
                       std::vector<std::size_t>   ds_ms_ns_lengths,
                       std::vector<std::size_t>   ds_ms_ns_strides,
                       std::vector<int32_t>       ds_ms_ns_modes,
                       std::vector<std::size_t>   e_ms_ns_lengths,
                       std::vector<std::size_t>   e_ms_ns_strides,
                       std::vector<int32_t>       e_ms_ns_modes,
                       ContractionUnaryOps const& unaryOps,
                       void*                      workspacePtr,
                       unsigned long              workspaceSize,
                       StreamConfig const&        streamConfig = StreamConfig{},
                       ContractionMetrics*        metrics      = nullptr) const;

        /// Accessors

        // Run-time solution parameters
        std::unique_ptr<ContractionSolutionParams> const& params() const;

        // Unique ID for the kernel
        size_t uid() const;

        // Kernel's name encoding
        std::string kernelName() const;

    protected:
        // Kernel Params
        std::unique_ptr<ContractionSolutionParams>                  mParams;
        // Shared by every thread that runs this kernel. const methods such as makeArgs
        // can still call non-const CK methods on it (e.g. IsSupportedArgument), because
        // unique_ptr does not propagate const. Only call methods that leave the device op
        // unchanged: per-call state, including scratch buffers, belongs in the argument.
        std::unique_ptr<ck::tensor_operation::device::BaseOperator> mDeviceOp;
    };

    template <ck::index_t NumDimM,
              ck::index_t NumDimN,
              ck::index_t NumDimK,
              typename ADataType,
              typename BDataType,
              typename DsDataType,
              typename EDataType,
              typename AElementwiseOperation,
              typename BElementwiseOperation,
              typename CDEElementwiseOperation,
              typename ComputeDataType>
    std::vector<std::unique_ptr<hiptensor::ContractionSolution>> enumerateContractionSolutions();

    // The operands of one contraction call as a kernel receives them: E = op(A) * op(B) (+ D).
    struct ContractionProblem
    {
        std::vector<std::size_t> aLengths;
        std::vector<std::size_t> aStrides;
        std::vector<int32_t>     aModes;
        std::vector<std::size_t> bLengths;
        std::vector<std::size_t> bStrides;
        std::vector<int32_t>     bModes;
        std::vector<std::size_t> dLengths;
        std::vector<std::size_t> dStrides;
        std::vector<int32_t>     dModes;
        std::vector<std::size_t> eLengths;
        std::vector<std::size_t> eStrides;
        std::vector<int32_t>     eModes;
        ContractionUnaryOps      unaryOps;
    };

    // Workspace in bytes that the solution's kernel needs for the problem, or std::nullopt if
    // the kernel cannot run the problem. No kernel can run a problem whose output has no mode
    // of A or no mode of B that is not a mode of A.
    std::optional<std::size_t> runnableWorkspaceSize(ContractionSolution const& solution,
                                                     ContractionProblem const&  problem);

    // Keeps, in their order, the candidates whose kernel can run every one of the problems
    // with at most workspaceSizeLimit bytes of workspace. Returns HIPTENSOR_STATUS_SUCCESS if
    // any candidate is kept, HIPTENSOR_STATUS_INSUFFICIENT_WORKSPACE if none is kept but some
    // could run the problems with more workspace, and HIPTENSOR_STATUS_NOT_SUPPORTED otherwise.
    hiptensorStatus_t keepRunnableSolutions(std::vector<ContractionSolution*>&     candidates,
                                            std::vector<ContractionProblem> const& problems,
                                            uint64_t workspaceSizeLimit);

    // Workspace in bytes that the candidates need to run the problems one after the other in
    // the same workspace: the least that one of them needs if least is true, otherwise the most,
    // which every one of them fits in. Candidates that cannot run every problem are left out;
    // std::nullopt if none can.
    std::optional<std::size_t>
        candidatesWorkspaceSize(std::vector<ContractionSolution*> const& candidates,
                                std::vector<ContractionProblem> const&   problems,
                                bool                                     least);

} // namespace hiptensor

#include "contraction_solution_impl.hpp"
