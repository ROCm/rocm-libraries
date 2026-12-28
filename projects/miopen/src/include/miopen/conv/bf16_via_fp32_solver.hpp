// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
#pragma once

#include <miopen/conv/solvers.hpp>

#include <string>

namespace miopen {
namespace solver {
namespace conv {

/// Runs a BF16 convolution with an FP32 solver: converts the inputs to FP32 in the workspace, runs
/// Inner there, and rounds its output to BF16.
///
/// This is for targets that have a fast FP32 kernel and no BF16 counterpart. The tensors have to be
/// packed, so the conversion is a linear copy that does not depend on the layout.
template <class Inner>
struct ConvBf16ViaFp32 final : ConvSolver
{
    const std::string& SolverDbId() const override
    {
        static const std::string id = Inner{}.SolverDbId() + "Bf16ViaFp32";
        return id;
    }

    bool IsApplicable(const ExecutionContext& ctx,
                      const miopen::conv::ProblemDescription& problem) const override;
    bool IsDynamic() const override { return Inner{}.IsDynamic(); }
    bool MayNeedWorkspace() const override { return true; }
    std::size_t GetWorkspaceSize(const ExecutionContext& ctx,
                                 const miopen::conv::ProblemDescription& problem) const override;
    float GetWti(const ExecutionContext& ctx,
                 const miopen::conv::ProblemDescription& problem) const override;
    ConvSolution GetSolution(const ExecutionContext& ctx,
                             const miopen::conv::ProblemDescription& problem) const override;
};

using ConvBinWinogradRxSf2x3g1Bf16ViaFp32 = ConvBf16ViaFp32<ConvBinWinogradRxSf2x3g1>;
using ConvBinWinogradRxSf3x2Bf16ViaFp32   = ConvBf16ViaFp32<ConvBinWinoRxS<3, 2>>;
using TransposedConvBinWinogradRxSf2x3g1Bf16ViaFp32 =
    ConvBf16ViaFp32<TransposedConvBinWinogradRxSf2x3g1>;
using TransposedConvBinWinogradRxSf3x2Bf16ViaFp32 = ConvBf16ViaFp32<TransposedConvBinWinoRxS<3, 2>>;

#ifndef CONV_BF16_VIA_FP32_CPP
extern template struct ConvBf16ViaFp32<ConvBinWinogradRxSf2x3g1>;
extern template struct ConvBf16ViaFp32<ConvBinWinoRxS<3, 2>>;
extern template struct ConvBf16ViaFp32<TransposedConvBinWinogradRxSf2x3g1>;
extern template struct ConvBf16ViaFp32<TransposedConvBinWinoRxS<3, 2>>;
#endif

} // namespace conv
} // namespace solver
} // namespace miopen
