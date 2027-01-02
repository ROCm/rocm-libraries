// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/conv/solvers.hpp>

#include <miopen/conv/data_invoke_params.hpp>
#include <miopen/env.hpp>
#include <miopen/handle.hpp>
#include <miopen/kernel_build_params.hpp>
#include <miopen/stringutils.hpp>

#include <cstdint>
#include <limits>
#include <vector>

MIOPEN_DECLARE_ENV_VAR_BOOL(MIOPEN_DEBUG_CONV_HIP_WINOGRAD_BF16)

namespace miopen {
namespace solver {
namespace conv {

using ProblemDescription = miopen::conv::ProblemDescription;

namespace {

constexpr std::size_t block_size  = 256;
constexpr std::size_t in_channels = 32; // per iteration of the kernel
constexpr std::size_t tile_size   = 2;
constexpr std::size_t tiles       = 16; // per group
constexpr std::size_t frequencies = 16;

constexpr std::size_t DivideUp(std::size_t x, std::size_t y) { return (x + y - 1) / y; }
constexpr std::size_t RoundUp(std::size_t x, std::size_t y) { return DivideUp(x, y) * y; }

/// Groups with 128 output channels transform the input half as often as groups with 64. They are
/// used if they don't add padding.
constexpr std::size_t GetOutChannelsPerGroup(std::size_t n_out)
{
    return RoundUp(n_out, 64) % 128 == 0 ? 128 : 64;
}

/// Backward-data is computed as a forward convolution of y, so "in" and "out" are used as they are
/// in the problem description.
struct Shape
{
    std::size_t out_channels; // per group
    std::size_t out_padded, in_padded, n_tiles;
    int64_t pad_h, pad_w;

    explicit Shape(const ProblemDescription& problem)
        : out_channels(GetOutChannelsPerGroup(problem.GetOutChannels())),
          out_padded(RoundUp(problem.GetOutChannels(), out_channels)),
          in_padded(RoundUp(problem.GetInChannels(), in_channels)),
          n_tiles(problem.GetBatchSize() * DivideUp(problem.GetOutHeight(), tile_size) *
                  DivideUp(problem.GetOutWidth(), tile_size)),
          pad_h(problem.IsDirectionForward() ? problem.GetPadH() : problem.GetBackwardPadH()),
          pad_w(problem.IsDirectionForward() ? problem.GetPadW() : problem.GetBackwardPadW())
    {
    }

    std::size_t GetFilterPairs() const { return out_padded * in_padded; }
    std::size_t GetFilterBytes() const { return GetFilterPairs() * frequencies * sizeof(uint16_t); }
};

KernelInfo
MakeKernel(const char* name, std::size_t out_channels, std::size_t groups_x, std::size_t groups_y)
{
    auto options = KernelBuildParameters{};
    options.Define("BLOCK_SIZE", block_size);
    options.Define("OUT_CHANNELS", out_channels);

    auto kernel         = KernelInfo{};
    kernel.l_wk         = {block_size, 1, 1};
    kernel.g_wk         = {groups_x * block_size, groups_y, 1};
    kernel.kernel_file  = "MIOpenConvWinogradBf16.cpp";
    kernel.kernel_name  = name;
    kernel.comp_options = options.GenerateFor(kbp::HIP{});
    return kernel;
}

} // namespace

bool ConvHipWinogradBf16::IsApplicable(const ExecutionContext& ctx,
                                       const ProblemDescription& problem) const
{
    if(env::disabled(MIOPEN_DEBUG_CONV_HIP_WINOGRAD_BF16))
        return false;
    if(!StartsWith(ctx.GetStream().GetDeviceName(), "gfx120"))
        return false;
    if(!ctx.use_hip_kernels)
        return false;
    if(!(problem.IsDirectionForward() || problem.IsDirectionBackwardData()))
        return false;
    if(!problem.Is2d() || !problem.IsBfp16() || problem.IsTensorsCasted())
        return false;
    if(problem.GetAlphaBetaCase() != DEFAULT || problem.GetBias() != 0)
        return false;
    if(!problem.IsLayoutDefault() || problem.HasNonPackedTensors())
        return false;
    if(!problem.AllTensorsDimsFitIntoInt())
        return false;
    if(problem.GetGroupCount() != 1)
        return false;
    if(!(problem.GetWeightsHeight() == 3 && problem.GetWeightsWidth() == 3 &&
         problem.GetKernelStrideH() == 1 && problem.GetKernelStrideW() == 1 &&
         problem.GetDilationH() == 1 && problem.GetDilationW() == 1))
        return false;
    // The kernel reads 4 adjacent pixels.
    if(problem.GetInWidth() < 4)
        return false;

    const auto shape           = Shape{problem};
    const auto is_pad_in_range = [](int64_t pad) { return 0 <= pad && pad <= 2; };
    if(!is_pad_in_range(shape.pad_h) || !is_pad_in_range(shape.pad_w))
        return false;

    // The kernels use int for these.
    constexpr std::size_t max_int = std::numeric_limits<int>::max();
    return shape.n_tiles <= max_int - tiles && shape.GetFilterPairs() <= max_int - block_size;
}

std::size_t ConvHipWinogradBf16::GetWorkspaceSize(const ExecutionContext&,
                                                  const ProblemDescription& problem) const
{
    return Shape{problem}.GetFilterBytes();
}

float ConvHipWinogradBf16::GetWti(const ExecutionContext&, const ProblemDescription&) const
{
    // Above the solvers without Winograd. F(2x2, 3x3) saves 36 / 16 = 2.25 of the multiplications.
    return 2.5f;
}

ConvSolution ConvHipWinogradBf16::GetSolution(const ExecutionContext&,
                                              const ProblemDescription& problem) const
{
    const auto shape        = Shape{problem};
    const auto filter_bytes = shape.GetFilterBytes();

    auto solution = ConvSolution{miopenStatusSuccess};
    solution.construction_params.push_back(MakeKernel("WinogradBf16TransformFilter",
                                                      shape.out_channels,
                                                      DivideUp(shape.GetFilterPairs(), block_size),
                                                      1));
    solution.construction_params.push_back(MakeKernel("WinogradBf16Conv",
                                                      shape.out_channels,
                                                      DivideUp(shape.n_tiles, tiles),
                                                      shape.out_padded / shape.out_channels));
    solution.workspace_sz = filter_bytes;

    const auto is_backward = static_cast<int>(problem.IsDirectionBackwardData());
    const auto batch       = static_cast<int>(problem.GetBatchSize());
    const auto n_in        = static_cast<int>(problem.GetInChannels());
    const auto in_height   = static_cast<int>(problem.GetInHeight());
    const auto in_width    = static_cast<int>(problem.GetInWidth());
    const auto n_out       = static_cast<int>(problem.GetOutChannels());
    const auto out_height  = static_cast<int>(problem.GetOutHeight());
    const auto out_width   = static_cast<int>(problem.GetOutWidth());
    const auto pad_h       = static_cast<int>(shape.pad_h);
    const auto pad_w       = static_cast<int>(shape.pad_w);
    const auto out_padded  = static_cast<int>(shape.out_padded);
    const auto in_padded   = static_cast<int>(shape.in_padded);

    solution.invoker_factory = [=](const std::vector<Kernel>& kernels) {
        const auto transform_filter = kernels[0];
        const auto convolve         = kernels[1];

        return [=](const Handle& handle, const AnyInvokeParams& any_params) {
            const auto& params    = any_params.CastTo<miopen::conv::DataInvokeParams>();
            const auto& tensors   = params.tensors;
            const auto& workspace = params.workSpace;
            if(workspace == nullptr || params.workSpaceSize < filter_bytes)
                MIOPEN_THROW("Not enough workspace for the transformed filter");

            handle.Run(transform_filter)(
                tensors.w, workspace, n_out, n_in, out_padded, in_padded, is_backward);
            const auto elapsed = handle.IsProfilingEnabled() ? handle.GetKernelTime() : 0.f;

            handle.Run(convolve)(tensors.in,
                                 workspace,
                                 tensors.out,
                                 batch,
                                 n_in,
                                 in_height,
                                 in_width,
                                 n_out,
                                 out_height,
                                 out_width,
                                 pad_h,
                                 pad_w,
                                 in_padded);
            if(handle.IsProfilingEnabled())
                handle.AccumKernelTime(elapsed);
        };
    };

    return solution;
}

} // namespace conv
} // namespace solver
} // namespace miopen
