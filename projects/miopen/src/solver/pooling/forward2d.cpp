// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/pooling/solvers.hpp>

#include <algorithm>

#include <miopen/pooling/invoke_params.hpp>
#include <miopen/datatype.hpp>
#include <miopen/pooling.hpp>
#include <miopen/kernel_build_params.hpp>
#include <miopen/hipoc_kernel.hpp>
#include <miopen/mlo_internal.hpp>
#include <miopen/solver/implicitgemm_util.hpp>

namespace miopen {

namespace solver {

namespace pooling {

namespace {

struct kernel_params
{
    int kernel_size_h;
    int kernel_size_w;
    int kernel_stride_h;
    int kernel_stride_w;
    int out_height;
    int out_width;
    int out_pix_tile0;
    int out_pix_tile1;

    kernel_params(const miopen::pooling::ProblemDescription& p,
                  const std::optional<PerformanceConfigPooling2dForward>& config = std::nullopt)
    {
        const auto& pd  = p.GetPooling();
        const auto& yd  = p.GetYDesc();
        kernel_size_h   = pd.lens[0];
        kernel_size_w   = pd.lens[1];
        kernel_stride_h = pd.strides[0];
        kernel_stride_w = pd.strides[1];
        out_height      = yd.GetLengths()[2];
        out_width       = yd.GetLengths()[3];
        out_pix_tile0   = 1;
        if(config)
        {
            out_pix_tile1 = config->out_pix_tile1;
        }
        else
        {
            out_pix_tile1 = out_height <= 8    ? 1 //
                            : out_height <= 32 ? 4 //
                                               : 8;
            if(out_height > 16 && out_height % 32 > 16)
                out_pix_tile1 = std::min(16, std::max(1, prePow2(out_pix_tile1 * kernel_stride_h)));
        }
    }
};

std::size_t sizeof_kernel_FLOAT(const miopen::pooling::ProblemDescription& problem)
{
    const auto datatype = problem.GetXDesc().GetType();
    return get_data_size(datatype);
}

std::size_t sizeof_kernel_FLOAT_ACCUM(const miopen::pooling::ProblemDescription& problem)
{
    const auto datatype = problem.GetXDesc().GetType();
    if(datatype == miopenHalf || datatype == miopenBFloat16)
        return get_data_size(miopenFloat); // mixed precision
    return get_data_size(datatype);
}

inline std::size_t RoundUpToMultiple(std::size_t v, std::size_t m)
{
    assert(m > 0);
    return ((v + m - 1) / m) * m;
}

// Compute amount of private memory required for holding the arrays defined
// in the "mloPoolingG" kernel:
//
// #define MLO_BOT_DATA_SZ0
//     ((MLO_POOLING_N_HORIZ_OUT_PIX - 1) * MLO_POOLING_STRIDE0 + MLO_POOLING_KERNEL_SZ0)
//
// #define MLO_BOT_DATA_SZ1
//    ((MLO_POOLING_N_VERT_OUT_PIX - 1) * MLO_POOLING_STRIDE1 + MLO_POOLING_KERNEL_SZ1)
//
// _FLOAT bot_data[MLO_BOT_DATA_SZ1][MLO_BOT_DATA_SZ0];
// _FLOAT_ACCUM res[MLO_POOLING_N_VERT_OUT_PIX][MLO_POOLING_N_HORIZ_OUT_PIX];
//
std::size_t sizeof_private_memory(const miopen::pooling::ProblemDescription& problem)
{
    const kernel_params kp(problem);

    // aliases to ease programming
    const auto& MLO_POOLING_KERNEL_SZ1      = kp.kernel_size_h;
    const auto& MLO_POOLING_STRIDE1         = kp.kernel_stride_h;
    const auto& MLO_POOLING_KERNEL_SZ0      = kp.kernel_size_w;
    const auto& MLO_POOLING_STRIDE0         = kp.kernel_stride_w;
    const auto& MLO_POOLING_N_HORIZ_OUT_PIX = kp.out_pix_tile0;
    // safer estimate of memory with max_out_pix_tile1
    assert(kp.out_pix_tile1 <= PerformanceConfigPooling2dForward::max_out_pix_tile1);
    const auto& MLO_POOLING_N_VERT_OUT_PIX = PerformanceConfigPooling2dForward::max_out_pix_tile1;

    const auto MLO_BOT_DATA_SZ0 =
        (static_cast<std::size_t>(MLO_POOLING_N_HORIZ_OUT_PIX) - 1) * MLO_POOLING_STRIDE0 +
        MLO_POOLING_KERNEL_SZ0;
    const auto MLO_BOT_DATA_SZ1 =
        (static_cast<std::size_t>(MLO_POOLING_N_VERT_OUT_PIX) - 1) * MLO_POOLING_STRIDE1 +
        MLO_POOLING_KERNEL_SZ1;

    const auto sizeof_bot_data = sizeof_kernel_FLOAT(problem) * MLO_BOT_DATA_SZ1 * MLO_BOT_DATA_SZ0;
    const auto sizeof_res      = sizeof_kernel_FLOAT_ACCUM(problem) * MLO_POOLING_N_VERT_OUT_PIX *
                            MLO_POOLING_N_HORIZ_OUT_PIX;

    MIOPEN_LOG_T("sizeof_bot_data " << sizeof_bot_data << "sizeof_res" << sizeof_res);

    /// \ref alignment_of_arrays_in_gpu_memory
    return RoundUpToMultiple(sizeof_bot_data, 16) + RoundUpToMultiple(sizeof_res, 16);
}

} // namespace

bool PoolingForward2d::IsApplicable(const ExecutionContext& context,
                                    const miopen::pooling::ProblemDescription& problem) const
{
    static const auto strict = TensorDescriptor::LayoutValidationMode::StrictDecreasingStrides;

    // the launch puts n * c on grid z (see GetSolution). workgroup ids y/z
    // are 16-bit, and a module launch with more than 65535 workgroups in y
    // or z either wraps silently (gfx12, wrong results with a success
    // status) or fails the launch on older targets, so a problem this size
    // has to be left to another solver. 65535, not 65536: multi-XCD gfx12
    // parts (e.g. gfx1250) page-fault at 65536 even though gfx1201 tolerates
    // it, matching the bound the cat and tensorOp solvers already use
    if(problem.GetYDesc().GetLengths()[0] * problem.GetYDesc().GetLengths()[1] > 65535)
        return false;

    return problem.GetDirection() == miopen::pooling::Direction::Forward &&
           problem.GetXDesc().GetNumDims() == 4 &&
           problem.GetXDesc().GetType() == problem.GetYDesc().GetType() &&
           (problem.GetXDesc().GetType() == miopenFloat ||
            problem.GetXDesc().GetType() == miopenHalf ||
            problem.GetXDesc().GetType() == miopenBFloat16) &&
           problem.GetXDesc().IsPossibleLayout4D5D("NCHW", strict) &&
           problem.GetYDesc().IsPossibleLayout4D5D("NCHW", strict) &&
           sizeof_private_memory(problem) <=
               TargetProperties::GetMaxWaveScratchSize() / context.GetStream().GetWavefrontWidth();
}

ConvSolution PoolingForward2d::GetSolution(const ExecutionContext& context,
                                           const miopen::pooling::ProblemDescription& problem,
                                           const PerformanceConfigPooling2dForward& config) const
{
    auto result = ConvSolution{miopenStatusSuccess};

    int tile_w = 0;
    int tile_h = 0;

    {
        auto kernel = KernelInfo{};

        kernel.kernel_file = "MIOpenPooling.cpp";
        kernel.kernel_name = "mloPoolingG";

        const kernel_params kp(problem, config);

        int batch_sz, n_outputs;
        std::tie(batch_sz, n_outputs, std::ignore, std::ignore) =
            miopen::tien<4>(problem.GetYDesc().GetLengths(), 1);

        const auto& pool_d   = problem.GetPooling();
        const auto wsp_index = pool_d.GetWorkspaceIndexMode();

        int grp_tile0 = config.local_size0;
        int grp_tile1 = config.local_size1;
        grp_tile1 /= kp.out_pix_tile1;
        while(grp_tile0 * grp_tile1 > 256 && grp_tile0 > 1)
            grp_tile0 >>= 1;

        tile_w = grp_tile0 * kp.out_pix_tile0;
        tile_h = grp_tile1 * kp.out_pix_tile1;

        const int g_wk_width  = (kp.out_width + tile_w - 1) / tile_w;
        const int g_wk_height = (kp.out_height + tile_h - 1) / tile_h;

        // The Y workgroups are the vertical tiles, the Z workgroups are batch * channel.
        const std::size_t n_channel_batch = static_cast<std::size_t>(n_outputs) * batch_sz;
        const bool linear_grid            = std::max<std::size_t>(g_wk_height, n_channel_batch) >
                                 GetMaxWorkgroupsYZ(context.GetStream().GetDeviceName());

        int pooling_method =
            (pool_d.GetMode() == miopenPoolingMax)
                ? MLO_POOLING_OP_MAX
                : ((pool_d.GetMode() == miopenPoolingAverage) ? MLO_POOLING_OP_AVE
                                                              : MLO_POOLING_OP_AVE_INCLUSIVE);

        auto build_params = KernelBuildParameters{
            {"MLO_POOLING_OP_ID", pooling_method},
            {"MLO_POOLING_KERNEL_SZ1", kp.kernel_size_h},
            {"MLO_POOLING_STRIDE1", kp.kernel_stride_h},
            {"MLO_POOLING_KERNEL_SZ0", kp.kernel_size_w},
            {"MLO_POOLING_STRIDE0", kp.kernel_stride_w},
            {"MLO_POOLING_N_HORIZ_OUT_PIX", kp.out_pix_tile0},
            {"MLO_POOLING_N_VERT_OUT_PIX", kp.out_pix_tile1},
            {"MLO_POOLING_GROUP_SZ0", grp_tile0},
            {"MLO_POOLING_GROUP_SZ1", grp_tile1},
            {"MLO_POOLING_INDEX_TYPE", get_pooling_index_type_name(pool_d.GetIndexType())},
        };

        if(problem.SaveIndex())
        {
            build_params << KernelBuildParameters{
                {"MLO_POOLING_SAVE_INDEX"},
                {"USE_IMG_INDEX", (wsp_index == miopenPoolingWorkspaceIndexImage ? 1 : 0)},
            };
        }
        if(linear_grid)
            build_params << KernelBuildParameters{{"MLO_POOLING_LINEAR_GRID", 1}};

        build_params << GetDataTypeKBP(problem.GetXDesc().GetType(),
                                       context.GetStream().GetDeviceName());

        kernel.comp_options = build_params.GenerateFor(kbp::HIP{});

        kernel.l_wk.push_back(grp_tile0);
        kernel.l_wk.push_back(grp_tile1);
        kernel.l_wk.push_back(1);

        // The original grid is (tiles_x * grp_tile0, tiles_y * grp_tile1, N * C) work-items. On
        // gfx12 the Y and Z workgroup IDs are 16 bits wide, so when the Y or Z workgroup count
        // exceeds the device limit the linear variant is used: all workgroups go to X, in
        // (batch * channel, vertical tile, horizontal tile) order. In that variant X carries
        // tiles * N * C * grp_tile0 work-items. That reaches 2^32 for tensors of a few hundred
        // MiB when the planes are tiny (for example N * C = 2^27 with a 32-wide tile
        // configuration), and ValidateGlobalWorkSize() then rejects the launch with
        // miopenStatusInternalError, where the original grid would have wrapped silently.
        // Otherwise nothing differs from the original launch.
        if(linear_grid)
        {
            kernel.g_wk.push_back(static_cast<std::size_t>(g_wk_width) * g_wk_height *
                                  n_channel_batch * grp_tile0);
            kernel.g_wk.push_back(grp_tile1);
            kernel.g_wk.push_back(1);
        }
        else
        {
            kernel.g_wk.push_back(static_cast<std::size_t>(g_wk_width) * grp_tile0);
            kernel.g_wk.push_back(static_cast<std::size_t>(g_wk_height) * grp_tile1);
            kernel.g_wk.push_back(n_channel_batch);
        }

        result.construction_params.push_back(kernel);
    }

    result.invoker_factory = [tile_w, tile_h](const std::vector<Kernel>& kernels) {
        return [=](const Handle& handle_, const AnyInvokeParams& raw_params) {
            decltype(auto) kernel = handle_.Run(kernels.front());
            decltype(auto) params = raw_params.CastTo<miopen::pooling::FwdInvokeParams>();

            const int n_x_tiles =
                (static_cast<int>(params.yDesc.GetLengths()[3]) + tile_w - 1) / tile_w;
            const int n_y_tiles =
                (static_cast<int>(params.yDesc.GetLengths()[2]) + tile_h - 1) / tile_h;

            kernel(params.x,
                   params.y,
                   params.workspace,
                   static_cast<int>(params.pooling.pads[0]),
                   static_cast<int>(params.pooling.pads[1]),
                   static_cast<int>(params.xDesc.GetLengths()[1]),
                   static_cast<int>(params.xDesc.GetLengths()[2]),
                   static_cast<int>(params.xDesc.GetLengths()[3]),
                   static_cast<int>(params.yDesc.GetLengths()[2]),
                   static_cast<int>(params.yDesc.GetLengths()[3]),
                   static_cast<int>(params.xDesc.GetStrides()[0]),
                   static_cast<int>(params.xDesc.GetStrides()[1]),
                   static_cast<int>(params.xDesc.GetStrides()[2]),
                   static_cast<int>(params.yDesc.GetStrides()[0]),
                   static_cast<int>(params.yDesc.GetStrides()[1]),
                   static_cast<int>(params.yDesc.GetStrides()[2]),
                   n_x_tiles,
                   n_y_tiles);
        };
    };

    return result;
}

bool PerformanceConfigPooling2dForward::IsValidValue(
    const miopen::pooling::ProblemDescription&) const
{
    if(!IsTwoPower<min_out_pix_tile1, max_out_pix_tile1>(out_pix_tile1))
        return false;
    if(!IsTwoPower<min_local_size0, max_local_size0>(local_size0))
        return false;
    if(!IsTwoPower<min_local_size1, max_local_size1>(local_size1))
        return false;
    // this constraint is enforced to avoid grp_tile1 becoming zero in GetSolution
    if(local_size1 / out_pix_tile1 < 1)
        return false;
    return true;
}

std::size_t
PoolingForward2d::GetWorkspaceSize(const ExecutionContext&,
                                   const miopen::pooling::ProblemDescription& problem) const
{
    if(problem.GetPooling().GetMode() != miopenPoolingMax)
        return 0;
    return problem.GetYDesc().GetElementSize() * get_data_size(problem.GetPooling().GetIndexType());
}

bool PoolingForward2d::IsValidPerformanceConfig(
    const ExecutionContext& context,
    const miopen::pooling::ProblemDescription& problem,
    const PerformanceConfigPooling2dForward& config) const
{
    return config.IsValid(context, problem);
}

PerformanceConfigPooling2dForward PoolingForward2d::GetDefaultPerformanceConfig(
    const ExecutionContext&, const miopen::pooling::ProblemDescription& problem) const
{
    PerformanceConfigPooling2dForward config;
    config.HeuristicInit(problem);
    return config;
}

} // namespace pooling

} // namespace solver

} // namespace miopen
