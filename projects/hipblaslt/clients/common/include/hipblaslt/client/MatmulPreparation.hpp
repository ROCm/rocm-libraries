// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// Converts a normalized MatmulProblem and command-line Arguments into the
// device-side allocation and descriptor values used by the hipBLASLt client.
// Host reference computation deliberately does not consume these structures:
// it works directly with HostNumerics Tensors and operation options.

#include "datatype_interface.hpp"
#include "hipblaslt_arguments.hpp"
#include <hipblaslt/client/MatmulProblem.hpp>
#include <hipblaslt/hipblaslt-ext.hpp>

#include <TensileLite/Client/hostnumerics/MxScaleStorageLayout.hpp>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <roc/hostnumerics/amd_gpu_layout/mx.hpp>
#include <span>
#include <vector>

namespace hipblaslt::client
{
    struct MatmulSwizzleParameters
    {
        size_t innerBlock;
        size_t vectorWidth;
        size_t packingFactor;
        size_t kBlockMultiple = 1;

        size_t kPaddingElements() const
        {
            // The gfx950 FP4 subtile keeps the original allocation granularity.
            return innerBlock * packingFactor * (kBlockMultiple == 2 ? 4 : 1);
        }
    };

    struct PreparedMatmulOperand
    {
        // Device allocation and binding facts after optional operand swizzling.
        size_t  elements      = 0;
        int64_t batchStride   = 0;
        size_t  scaleElements = 0;
        // Present only for block scaling. The HostNumerics plan is the single
        // authority for natural shape, physical layout, and exact byte counts.
        std::optional<roc::hostnumerics::amd_gpu_layout::MxScaleStoragePlan> mxScaleStorage;
        bool replacedUnsupportedBatchStride = false;
    };

    // Product execution state derived from a checked MatmulProblem and the
    // API-facing Arguments. It contains device allocation/descriptor policy;
    // reference arithmetic consumes Tensors directly rather than this plan.
    struct PreparedMatmulProblem
    {
        PreparedMatmulOperand a;
        PreparedMatmulOperand b;
        size_t                outputCopyElements = 0;
        size_t                biasElements       = 0;
        size_t                scaleAlphaElements = 0;
        hipblasLtEpilogue_t   epilogue           = HIPBLASLT_EPILOGUE_DEFAULT;
        bool                  epilogueEnabled    = false;
        computeTypeInterface  alpha{};
        computeTypeInterface  beta{};
    };

    struct MatmulPreparation
    {
        std::vector<PreparedMatmulProblem> problems;
        int64_t                            rotatingBytes = 0;
    };

    bool supportsMatmulSwizzle(hipDataType dataType);

    bool needsMatmulHostC(const Arguments& arguments, bool checksOutput);

    bool canGenerateDenseHplInputs(const Arguments&               arguments,
                                   std::span<const MatmulProblem> problems,
                                   bool                           checksOutput);

    hipblasLtOrder_t matmulOrderForDataType(hipDataType dataType);

    hipblasLtMatmulMatrixScale_t matmulScaleMode(hipblaslt_scaling_format format);

    hipblasLtEpilogue_t matmulEpilogue(const Arguments& arguments);

    hipblaslt_ext::GemmEpilogue makeExtEpilogue(const Arguments&     arguments,
                                                const MatmulProblem& problem,
                                                hipblasLtEpilogue_t  mode);

    MatmulSwizzleParameters matmulSwizzleParameters(hipDataType          dataType,
                                                    hipblasComputeType_t computeType,
                                                    int                  architecture);

    // A and B accept separate physical scale layouts because their independent
    // scaling formats may select different kernel ABIs.
    MatmulPreparation
        prepareMatmulProblems(const Arguments&                              arguments,
                              std::span<const MatmulProblem>                matmulProblems,
                              const MatmulDataTypes&                        dataTypes,
                              bool                                          swizzleA,
                              bool                                          swizzleB,
                              hipblaslt::hostnumerics::MxScaleStorageLayout scaleLayoutA,
                              hipblaslt::hostnumerics::MxScaleStorageLayout scaleLayoutB,
                              int                                           architecture);
} // namespace hipblaslt::client
