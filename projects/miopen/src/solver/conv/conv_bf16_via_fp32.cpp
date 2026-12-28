// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#define CONV_BF16_VIA_FP32_CPP

#include <miopen/conv/bf16_via_fp32_solver.hpp>

#include <miopen/conv/data_invoke_params.hpp>
#include <miopen/env.hpp>
#include <miopen/handle.hpp>
#include <miopen/kernel_build_params.hpp>
#include <miopen/stringutils.hpp>
#include <miopen/subbuffers.hpp>

#include <algorithm>
#include <type_traits>
#include <vector>

MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_BF16_VIA_FP32)

namespace miopen {
namespace solver {
namespace conv {

using ProblemDescription = miopen::conv::ProblemDescription;
using InvokeParams       = miopen::conv::TransposeConvInvokeParams;

namespace {

constexpr std::size_t block_size = 256;
constexpr std::size_t unroll     = 4;

TensorDescriptor ToFp32(const TensorDescriptor& desc)
{
    return {miopenFloat, desc.GetLengths(), desc.GetStrides()};
}

ProblemDescription ToFp32(const ProblemDescription& problem)
{
    return {ToFp32(problem.GetIn()),
            ToFp32(problem.GetWeights()),
            ToFp32(problem.GetOut()),
            problem.GetConv(),
            problem.GetDirection(),
            problem.GetBias(),
            problem.GetAlpha(),
            problem.GetBeta()};
}

/// Places the FP32 tensors in the workspace, after the part that the inner solver uses.
struct WorkspaceLayout
{
    std::size_t in, weights, out, total;

    WorkspaceLayout(std::size_t inner_size, const ProblemDescription& problem)
    {
        const auto alignment = GetSubbufferAlignment();
        auto end             = inner_size;
        const auto place     = [&](const TensorDescriptor& desc) {
            const auto begin = (end + alignment - 1) / alignment * alignment;
            end              = begin + desc.GetElementSpace() * sizeof(float);
            return begin;
        };
        in      = place(problem.GetIn());
        weights = place(problem.GetWeights());
        out     = place(problem.GetOut());
        total   = end;
    }
};

KernelInfo MakeCastKernel(const TensorDescriptor& desc, bool to_fp32)
{
    const auto items = (desc.GetElementSpace() + unroll - 1) / unroll;

    auto options = KernelBuildParameters{};
    options.Define("BLOCK_SIZE", block_size);
    options.Define("UNROLL", unroll);

    auto kernel         = KernelInfo{};
    kernel.l_wk         = {block_size, 1, 1};
    kernel.g_wk         = {(items + block_size - 1) / block_size * block_size, 1, 1};
    kernel.kernel_file  = "MIOpenBf16Fp32Cast.cpp";
    kernel.kernel_name  = to_fp32 ? "CastBf16ToFp32" : "CastFp32ToBf16";
    kernel.comp_options = options.GenerateFor(kbp::HIP{});
    return kernel;
}

/// Shapes where GEMM on the original BF16 tensors is faster. Find does not reliably detect this: it
/// compares the sums of kernel times, which overstate GEMM solutions that run many short kernels.
/// The limits come from measurements on gfx1201.
bool IsGemmFaster(const ProblemDescription& problem)
{
    // For the backward directions, "in" is y and "out" is x.
    if(problem.IsDirectionBackwardWrW())
    {
        // The image takes the place of the filter, and Winograd is slow for large filters unless
        // there are enough channels.
        constexpr std::size_t max_pixels_per_channel = 40;
        const auto pixels   = problem.GetOutHeight() * problem.GetOutWidth();
        const auto channels = std::min(problem.GetInChannels(), problem.GetOutChannels());
        return pixels > max_pixels_per_channel * channels;
    }
    if(problem.IsDirectionBackwardData())
        return problem.GetOutChannels() < 8;
    return false;
}

template <class Inner>
ConvSolution GetInnerSolution(const ExecutionContext& ctx, const ProblemDescription& problem)
{
    if constexpr(IsTunable<Inner>::value)
        return Inner{}.GetSolution(ctx, problem, Inner{}.GetDefaultPerformanceConfig(ctx, problem));
    else
        return Inner{}.GetSolution(ctx, problem);
}

InvokeParams FromApiParams(const AnyInvokeParams& params, bool is_wrw)
{
    if(is_wrw)
        return InvokeParams{params.CastTo<miopen::conv::WrWInvokeParams>()};
    return InvokeParams{params.CastTo<miopen::conv::DataInvokeParams>()};
}

} // namespace

template <class Inner>
bool ConvBf16ViaFp32<Inner>::IsApplicable(const ExecutionContext& ctx,
                                          const ProblemDescription& problem) const
{
    if(env::disabled(MIOPEN_DEBUG_CONV_BF16_VIA_FP32))
        return false;
    // The other targets either have BF16 kernels or have not been measured.
    if(!StartsWith(ctx.GetStream().GetDeviceName(), "gfx120"))
        return false;
    if(!ctx.use_hip_kernels)
        return false;
    if(!problem.IsBfp16() || problem.IsTensorsCasted())
        return false;
    if(problem.GetAlphaBetaCase() != DEFAULT)
        return false;
    if(problem.HasNonPackedTensors())
        return false;
    if(IsGemmFaster(problem))
        return false;
    return Inner{}.IsApplicable(ctx, ToFp32(problem));
}

template <class Inner>
std::size_t ConvBf16ViaFp32<Inner>::GetWorkspaceSize(const ExecutionContext& ctx,
                                                     const ProblemDescription& problem) const
{
    return WorkspaceLayout{Inner{}.GetWorkspaceSize(ctx, ToFp32(problem)), problem}.total;
}

template <class Inner>
float ConvBf16ViaFp32<Inner>::GetWti(const ExecutionContext& ctx,
                                     const ProblemDescription& problem) const
{
    return Inner{}.GetWti(ctx, ToFp32(problem));
}

template <class Inner>
ConvSolution ConvBf16ViaFp32<Inner>::GetSolution(const ExecutionContext& ctx,
                                                 const ProblemDescription& problem) const
{
    const auto fp32_problem = ToFp32(problem);

    auto solution = GetInnerSolution<Inner>(ctx, fp32_problem);
    if(!solution.Succeeded() || !solution.invoker_factory)
        return solution;

    const auto is_wrw = problem.IsDirectionBackwardWrW();
    const auto layout = WorkspaceLayout{Inner{}.GetWorkspaceSize(ctx, fp32_problem), problem};
    const auto inner_factory = *solution.invoker_factory;
    const auto inner_kernels = solution.construction_params.size();

    // Backward-weights reads "out" (x) and writes the weights, the other directions do the
    // opposite.
    solution.construction_params.push_back(MakeCastKernel(problem.GetIn(), true));
    solution.construction_params.push_back(MakeCastKernel(problem.GetWeights(), !is_wrw));
    solution.construction_params.push_back(MakeCastKernel(problem.GetOut(), is_wrw));
    solution.workspace_sz = layout.total;

    solution.invoker_factory = [=](const std::vector<Kernel>& kernels) {
        const auto casts = kernels.begin() + inner_kernels;
        const auto inner = inner_factory({kernels.begin(), casts});

        const auto cast_in      = casts[0];
        const auto cast_weights = casts[1];
        const auto cast_out     = casts[2];

        return [=](const Handle& handle, const AnyInvokeParams& any_params) {
            auto params = FromApiParams(any_params, is_wrw);
            if(params.workspace == nullptr || params.workspaceSize < layout.total)
                MIOPEN_THROW("Not enough workspace for the FP32 copies of the tensors");

            const auto in_size      = params.inDesc.GetElementSpace();
            const auto weights_size = params.wDesc.GetElementSpace();
            const auto out_size     = params.outDesc.GetElementSpace();

            const auto make_buffer = [&](std::size_t offset, std::size_t size) {
                return handle.CreateSubBuffer(params.workspace, offset, size * sizeof(float));
            };
            const auto in      = make_buffer(layout.in, in_size);
            const auto weights = make_buffer(layout.weights, weights_size);
            const auto out     = make_buffer(layout.out, out_size);

            auto elapsed          = 0.f;
            const auto count_time = [&] {
                if(handle.IsProfilingEnabled())
                    elapsed += handle.GetKernelTime();
            };

            handle.Run(cast_in)(params.in, in.get(), static_cast<uint64_t>(in_size));
            count_time();
            if(is_wrw)
                handle.Run(cast_out)(
                    params.out_as_input, out.get(), static_cast<uint64_t>(out_size));
            else
                handle.Run(cast_weights)(
                    params.w, weights.get(), static_cast<uint64_t>(weights_size));
            count_time();

            auto fp32_params         = params;
            fp32_params.inDesc       = ToFp32(params.inDesc);
            fp32_params.wDesc        = ToFp32(params.wDesc);
            fp32_params.outDesc      = ToFp32(params.outDesc);
            fp32_params.in           = in.get();
            fp32_params.w            = weights.get();
            fp32_params.w_as_output  = weights.get();
            fp32_params.out          = out.get();
            fp32_params.out_as_input = out.get();
            if(is_wrw)
                inner(handle, fp32_params.ToWrWInvokeParams());
            else
                inner(handle, fp32_params.ToDataInvokeParams());
            count_time();

            if(is_wrw)
                handle.Run(cast_weights)(
                    weights.get(), params.w_as_output, static_cast<uint64_t>(weights_size));
            else
                handle.Run(cast_out)(out.get(), params.out, static_cast<uint64_t>(out_size));
            count_time();

            if(handle.IsProfilingEnabled())
            {
                handle.ResetKernelTime();
                handle.AccumKernelTime(elapsed);
            }
        };
    };

    return solution;
}

template struct MIOPEN_INTERNALS_EXPORT ConvBf16ViaFp32<ConvBinWinogradRxSf2x3g1>;
template struct MIOPEN_INTERNALS_EXPORT ConvBf16ViaFp32<ConvBinWinoRxS<3, 2>>;
template struct MIOPEN_INTERNALS_EXPORT ConvBf16ViaFp32<TransposedConvBinWinogradRxSf2x3g1>;
template struct MIOPEN_INTERNALS_EXPORT ConvBf16ViaFp32<TransposedConvBinWinoRxS<3, 2>>;

} // namespace conv
} // namespace solver
} // namespace miopen
