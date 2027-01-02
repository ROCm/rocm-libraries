// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/config.h>
#include <miopen/conv/wrw_invoke_params.hpp>
#include <miopen/conv/solvers.hpp>
#include <miopen/env.hpp>
#include <miopen/kernel_info.hpp>
#include <miopen/stringutils.hpp>

#include <algorithm>
#include <limits>
#include <string>

MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FMA_WRW_3D)

namespace miopen {
namespace solver {
namespace conv {

#if MIOPEN_BACKEND_HIP
namespace {

using Problem = miopen::conv::ProblemDescription;

constexpr std::size_t BlockSize    = 128;
constexpr std::size_t Tile         = 8;
constexpr std::size_t MaxSplits    = 256;
constexpr std::size_t MaxWorkspace = std::size_t{64} * 1024 * 1024;

// The cache key omits the input batch size and the first two weight dimensions.
// Check these relationships again when reusing a cached invoker.
bool ValidGroupedShapes(const TensorDescriptor& dy,
                        const TensorDescriptor& weights,
                        const TensorDescriptor& input,
                        int groups)
{
    const auto& x = input.GetLengths();
    const auto& y = dy.GetLengths();
    const auto& w = weights.GetLengths();
    if(groups <= 0 || x.size() != 5 || y.size() != 5 || w.size() != 5)
        return false;

    const auto g = static_cast<std::size_t>(groups);
    return x[0] == y[0] && y[1] == w[0] && y[1] % g == 0 && x[1] % g == 0 && x[1] / g == w[1];
}

// The main kernel writes one FP32 partial per weight, independent of the I/O type.
std::size_t PartialBytes(const Problem& p)
{
    return p.GetWeights().GetElementSize() * sizeof(float);
}

std::size_t Splits(const Problem& p)
{
    const auto positions = p.GetBatchSize() * p.GetInDepth() * p.GetInHeight() * p.GetInWidth();
    return std::min({MaxSplits, (positions + 4095) / 4096, MaxWorkspace / PartialBytes(p)});
}

std::size_t Blocks(const Problem& p)
{
    const auto groups = p.GetGroupCount();
    const auto ct     = (p.GetOutChannels() / groups + Tile - 1) / Tile;
    const auto kt     = (p.GetInChannels() / groups + Tile - 1) / Tile;
    return groups * ct * kt * p.GetWeightsDepth() * p.GetWeightsHeight() * p.GetWeightsWidth();
}

} // namespace

bool ConvHipImplicitGemmFmaWrW3d::IsApplicable(const ExecutionContext& ctx, const Problem& p) const
{
    if(env::disabled(MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FMA_WRW_3D) || !ctx.use_hip_kernels)
        return false;

    // RDNA. Family prefixes rather than a bare "gfx12", which would also match gfx125X.
    const std::string dev_name = ctx.GetStream().GetDeviceName();
    if(!StartsWith(dev_name, "gfx101") && !StartsWith(dev_name, "gfx103") &&
       !StartsWith(dev_name, "gfx110") && !StartsWith(dev_name, "gfx115") &&
       !StartsWith(dev_name, "gfx117") && !StartsWith(dev_name, "gfx120"))
        return false;

    if(!p.Is3d() || !p.IsDirectionBackwardWrW() || (!p.IsFp32() && !p.IsFp16() && !p.IsBfp16()) ||
       p.GetConv().paddingMode != miopenPaddingDefault || p.GetAlphaBetaCase() != DEFAULT ||
       p.IsTensorsCasted() || (!p.IsLayoutDefault() && !p.IsLayoutNHWC()) ||
       p.HasNonPackedTensors() || !p.AllTensorsLengthsFitIntoInt() ||
       !ValidGroupedShapes(p.GetIn(), p.GetWeights(), p.GetOut(), p.GetGroupCount()))
        return false;

    // Keep flattened tensor offsets and the last loop increment in signed int range.
    constexpr auto max = std::numeric_limits<int>::max();
    if(PartialBytes(p) > MaxWorkspace || p.GetOut().GetElementSize() > max ||
       p.GetIn().GetElementSize() > max - MaxSplits * BlockSize)
        return false;

    // The input coordinate is output * stride + tap * dilation - pad.
    const auto valid = [](std::size_t len, std::size_t filter, int stride, int dilation, int pad) {
        return len > 0 && filter > 0 && stride > 0 && dilation > 0 && pad >= 0 &&
               (len - 1) * stride + (filter - 1) * dilation <= std::numeric_limits<int>::max();
    };
    return valid(p.GetInDepth(),
                 p.GetWeightsDepth(),
                 p.GetKernelStrideD(),
                 p.GetDilationD(),
                 p.GetPadD()) &&
           valid(p.GetInHeight(),
                 p.GetWeightsHeight(),
                 p.GetKernelStrideH(),
                 p.GetDilationH(),
                 p.GetPadH()) &&
           valid(p.GetInWidth(),
                 p.GetWeightsWidth(),
                 p.GetKernelStrideW(),
                 p.GetDilationW(),
                 p.GetPadW()) &&
           Blocks(p) <= max / BlockSize;
}

size_t ConvHipImplicitGemmFmaWrW3d::GetWorkspaceSize(const ExecutionContext&,
                                                     const Problem& p) const
{
    return Splits(p) * PartialBytes(p);
}

ConvSolution ConvHipImplicitGemmFmaWrW3d::GetSolution(const ExecutionContext& ctx,
                                                      const Problem& problem) const
{
    ConvSolution result;
    const int splits  = static_cast<int>(Splits(problem));
    const int weights = static_cast<int>(problem.GetWeights().GetElementSize());
    const auto bytes  = GetWorkspaceSize(ctx, problem);
    std::string dtype = "float";
    if(problem.IsFp16())
        dtype = "__half";
    else if(problem.IsBfp16())
        dtype = "__hip_bfloat16";
    KernelInfo kernel;
    kernel.comp_options = " -DIO_DTYPE=" + dtype + " -DCONV_CHANNELS_LAST=" +
                          std::to_string(static_cast<int>(problem.IsLayoutNHWC()));
    kernel.kernel_file = "MIOpenConvWrW3dFmaHip.cpp";
    kernel.kernel_name = "MIOpenConvWrW3dFmaHip";
    kernel.l_wk        = {BlockSize, 1, 1};
    kernel.g_wk        = {Blocks(problem) * BlockSize, Splits(problem), 1};
    result.construction_params.push_back(kernel);
    kernel.kernel_name = "MIOpenConvWrW3dFmaReduce";
    kernel.g_wk        = {((weights + BlockSize - 1) / BlockSize) * BlockSize, 1, 1};
    result.construction_params.push_back(kernel);

    // Backward weights passes dy as In and the original input as Out.
    const int n      = static_cast<int>(problem.GetBatchSize());
    const int c      = static_cast<int>(problem.GetOutChannels());
    const int di     = static_cast<int>(problem.GetOutDepth());
    const int hi     = static_cast<int>(problem.GetOutHeight());
    const int wi     = static_cast<int>(problem.GetOutWidth());
    const int k      = static_cast<int>(problem.GetInChannels());
    const int z      = static_cast<int>(problem.GetWeightsDepth());
    const int y      = static_cast<int>(problem.GetWeightsHeight());
    const int x      = static_cast<int>(problem.GetWeightsWidth());
    const int d_o    = static_cast<int>(problem.GetInDepth());
    const int ho     = static_cast<int>(problem.GetInHeight());
    const int wo     = static_cast<int>(problem.GetInWidth());
    const int sd     = problem.GetKernelStrideD();
    const int sh     = problem.GetKernelStrideH();
    const int sw     = problem.GetKernelStrideW();
    const int pd     = problem.GetPadD();
    const int ph     = problem.GetPadH();
    const int pw     = problem.GetPadW();
    const int dd     = problem.GetDilationD();
    const int dh     = problem.GetDilationH();
    const int dw     = problem.GetDilationW();
    const int groups = problem.GetGroupCount();

    result.invoker_factory = [=](const std::vector<Kernel>& kernels) {
        const auto main   = kernels[0];
        const auto reduce = kernels[1];
        return [=](const Handle& handle, const AnyInvokeParams& params) {
            const auto& invoke = params.CastTo<miopen::conv::WrWInvokeParams>();
            const auto& t      = invoke.tensors;
            if(!ValidGroupedShapes(t.dyDesc, t.dwDesc, t.xDesc, groups))
                MIOPEN_THROW(miopenStatusBadParm, "Inconsistent 3D weight gradient tensor shapes");
            if(invoke.workSpace == nullptr || invoke.workSpaceSize < bytes)
                MIOPEN_THROW(miopenStatusBadParm, "Insufficient workspace for weight gradients");
            handle.Run(main)(t.x,
                             t.dy,
                             invoke.workSpace,
                             n,
                             c,
                             di,
                             hi,
                             wi,
                             k,
                             z,
                             y,
                             x,
                             d_o,
                             ho,
                             wo,
                             sd,
                             sh,
                             sw,
                             pd,
                             ph,
                             pw,
                             dd,
                             dh,
                             dw,
                             groups);
            const float elapsed = handle.IsProfilingEnabled() ? handle.GetKernelTime() : 0.0f;
            handle.Run(reduce)(invoke.workSpace, t.dw, weights, splits);
            if(handle.IsProfilingEnabled())
                handle.AccumKernelTime(elapsed);
        };
    };
    result.workspace_sz = bytes;
    result.solver_id    = SolverDbId();
    return result;
}
#else
size_t ConvHipImplicitGemmFmaWrW3d::GetWorkspaceSize(const ExecutionContext&,
                                                     const miopen::conv::ProblemDescription&) const
{
    return 0;
}
bool ConvHipImplicitGemmFmaWrW3d::IsApplicable(const ExecutionContext&,
                                               const miopen::conv::ProblemDescription&) const
{
    return false;
}

ConvSolution ConvHipImplicitGemmFmaWrW3d::GetSolution(const ExecutionContext&,
                                                      const miopen::conv::ProblemDescription&) const
{
    return ConvSolution{miopenStatusNotImplemented};
}

#endif

} // namespace conv
} // namespace solver
} // namespace miopen
