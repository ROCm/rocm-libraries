// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/config.h>
#include <miopen/conv/data_invoke_params.hpp>
#include <miopen/conv/solvers.hpp>
#include <miopen/env.hpp>
#include <miopen/kernel_info.hpp>
#include <miopen/stringutils.hpp>

#include <limits>
#include <string>

MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FMA_BWD_DATA_3D)

namespace miopen {
namespace solver {
namespace conv {

#if MIOPEN_BACKEND_HIP
namespace {

using Problem                   = miopen::conv::ProblemDescription;
constexpr std::size_t BlockSize = 256;
constexpr std::size_t TileM     = 128;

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

std::size_t TileN(const Problem& p)
{
    const auto channels = p.GetOutChannels() / p.GetGroupCount();
    return channels <= 32 ? 32 : (channels <= 64 ? 64 : 128);
}

// Each phase gets enough blocks for phase zero, which has the most dx positions.
std::size_t GridX(const Problem& p)
{
    const std::size_t sd = p.GetKernelStrideD();
    const std::size_t sh = p.GetKernelStrideH();
    const std::size_t sw = p.GetKernelStrideW();
    if(sd == 0 || sh == 0 || sw == 0)
        return 0;
    const auto m = p.GetBatchSize() * ((p.GetOutDepth() + sd - 1) / sd) *
                   ((p.GetOutHeight() + sh - 1) / sh) * ((p.GetOutWidth() + sw - 1) / sw);
    return ((m + TileM - 1) / TileM) * sd * sh * sw * BlockSize;
}

std::size_t GridY(const Problem& p)
{
    const auto groups = p.GetGroupCount();
    return groups * ((p.GetOutChannels() / groups + TileN(p) - 1) / TileN(p));
}

// Bound phase decomposition and signed coordinates before computing the grid.
bool ValidAxis(std::size_t len, std::size_t filter, int pad, int stride, int dilation)
{
    constexpr auto max = std::numeric_limits<int>::max();
    return stride > 0 && stride <= 16 && pad >= 0 && dilation > 0 && len + pad + stride <= max &&
           (filter - 1) * dilation <= max;
}

} // namespace

bool ConvHipImplicitGemmFmaBwdData3d::IsApplicable(const ExecutionContext& ctx,
                                                   const Problem& p) const
{
    if(env::disabled(MIOPEN_DEBUG_CONV_IMPLICIT_GEMM_HIP_FMA_BWD_DATA_3D) || !ctx.use_hip_kernels)
        return false;

    // RDNA. Family prefixes rather than a bare "gfx12", which would also match gfx125X.
    const std::string dev_name = ctx.GetStream().GetDeviceName();
    if(!StartsWith(dev_name, "gfx101") && !StartsWith(dev_name, "gfx103") &&
       !StartsWith(dev_name, "gfx110") && !StartsWith(dev_name, "gfx115") &&
       !StartsWith(dev_name, "gfx117") && !StartsWith(dev_name, "gfx120"))
        return false;

    if(!p.Is3d() || !p.IsDirectionBackwardData() || (!p.IsFp32() && !p.IsFp16() && !p.IsBfp16()) ||
       p.GetConv().paddingMode != miopenPaddingDefault || p.GetAlphaBetaCase() != DEFAULT ||
       p.IsTensorsCasted() || (!p.IsLayoutDefault() && !p.IsLayoutNHWC()) ||
       p.HasNonPackedTensors() || !p.AllTensorsLengthsFitIntoInt() ||
       !ValidGroupedShapes(p.GetIn(), p.GetWeights(), p.GetOut(), p.GetGroupCount()))
        return false;

    if(!ValidAxis(p.GetOutDepth(),
                  p.GetWeightsDepth(),
                  p.GetPadD(),
                  p.GetKernelStrideD(),
                  p.GetDilationD()) ||
       !ValidAxis(p.GetOutHeight(),
                  p.GetWeightsHeight(),
                  p.GetPadH(),
                  p.GetKernelStrideH(),
                  p.GetDilationH()) ||
       !ValidAxis(p.GetOutWidth(),
                  p.GetWeightsWidth(),
                  p.GetPadW(),
                  p.GetKernelStrideW(),
                  p.GetDilationW()))
        return false;

    // The kernel uses int for the flattened reduction loop and rounded channel indices.
    constexpr auto max = std::numeric_limits<int>::max();
    if(p.GetWeights().GetElementSize() > max || p.GetInChannels() > max - 16 ||
       p.GetOutChannels() > max - 128 || p.GetOut().GetElementSize() > max)
        return false;
    const auto grid_x = GridX(p);
    return grid_x > 0 && grid_x <= 0x7fffffff && GridY(p) <= 0xffff;
}

ConvSolution ConvHipImplicitGemmFmaBwdData3d::GetSolution(const ExecutionContext&,
                                                          const Problem& problem) const
{
    ConvSolution result;
    std::string dtype = "float";
    if(problem.IsFp16())
        dtype = "__half";
    else if(problem.IsBfp16())
        dtype = "__hip_bfloat16";
    KernelInfo kernel;
    kernel.kernel_file  = "MIOpenConvDgrad3dFmaHip.cpp";
    kernel.kernel_name  = "MIOpenConvDgrad3dFmaHip";
    kernel.l_wk         = {BlockSize, 1, 1};
    kernel.g_wk         = {GridX(problem), GridY(problem), 1};
    kernel.comp_options = " -DIO_DTYPE=" + dtype + " -DCONV_CHANNELS_LAST=" +
                          std::to_string(static_cast<int>(problem.IsLayoutNHWC())) +
                          " -DTILE_N=" + std::to_string(TileN(problem));
    result.construction_params.push_back(kernel);

    // MIOpen backward data passes dy as In and dx as Out.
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
        const auto kern = kernels[0];
        return [=](const Handle& handle, const AnyInvokeParams& params) {
            const auto& t = params.CastTo<miopen::conv::DataInvokeParams>().tensors;
            if(!ValidGroupedShapes(t.inDesc, t.wDesc, t.outDesc, groups))
                MIOPEN_THROW(miopenStatusBadParm, "Inconsistent 3D input gradient tensor shapes");
            handle.Run(kern)(t.in,
                             t.w,
                             t.out,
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
        };
    };
    result.solver_id = SolverDbId();
    return result;
}
#else
bool ConvHipImplicitGemmFmaBwdData3d::IsApplicable(const ExecutionContext&,
                                                   const miopen::conv::ProblemDescription&) const
{
    return false;
}

ConvSolution
ConvHipImplicitGemmFmaBwdData3d::GetSolution(const ExecutionContext&,
                                             const miopen::conv::ProblemDescription&) const
{
    return ConvSolution{miopenStatusNotImplemented};
}

#endif

} // namespace conv
} // namespace solver
} // namespace miopen
