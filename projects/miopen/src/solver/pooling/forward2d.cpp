// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include "launch2d.hpp"

#include <miopen/pooling/invoke_params.hpp>
#include <miopen/datatype.hpp>
#include <miopen/pooling.hpp>
#include <miopen/kernel_build_params.hpp>
#include <miopen/mlo_internal.hpp>
#include <miopen/solver/implicitgemm_util.hpp>

namespace miopen {

namespace solver {

namespace pooling {

namespace {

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
    const auto& pd                             = problem.GetPooling();
    const auto MLO_POOLING_KERNEL_SZ1          = pd.lens[0];
    const auto MLO_POOLING_STRIDE1             = pd.strides[0];
    const auto MLO_POOLING_KERNEL_SZ0          = pd.lens[1];
    constexpr auto MLO_POOLING_N_HORIZ_OUT_PIX = 1;
    constexpr auto MLO_POOLING_N_VERT_OUT_PIX =
        PerformanceConfigPooling2dForward::max_out_pix_tile1;

    const auto MLO_BOT_DATA_SZ0 = static_cast<std::size_t>(MLO_POOLING_KERNEL_SZ0);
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

    return IsPooling2dProblem<OperationType::Forward>(problem) &&
           problem.GetXDesc().GetType() == problem.GetYDesc().GetType() &&
           (problem.GetXDesc().GetType() == miopenFloat ||
            problem.GetXDesc().GetType() == miopenHalf ||
            problem.GetXDesc().GetType() == miopenBFloat16) &&
           problem.GetXDesc().IsPossibleLayout4D5D("NCHW", strict) &&
           problem.GetYDesc().IsPossibleLayout4D5D("NCHW", strict) &&
           sizeof_private_memory(problem) <= TargetProperties::GetMaxWaveScratchSize() /
                                                 context.GetStream().GetWavefrontWidth() &&
           FindPooling2dConfig<PerformanceConfigPooling2dForward>(context, problem).has_value();
}

ConvSolution PoolingForward2d::GetSolution(const ExecutionContext& context,
                                           const miopen::pooling::ProblemDescription& problem,
                                           const PerformanceConfigPooling2dForward& config) const
{
    const auto launch = GetPooling2dLaunch(context, problem, config);
    if(!launch)
        return ConvSolution{miopenStatusNotImplemented};

    auto result = ConvSolution{miopenStatusSuccess};

    {
        auto kernel = KernelInfo{};

        kernel.kernel_file = "MIOpenPooling.cpp";
        kernel.kernel_name = "mloPoolingG";

        const auto& pool_d   = problem.GetPooling();
        const auto wsp_index = pool_d.GetWorkspaceIndexMode();

        int pooling_method =
            (pool_d.GetMode() == miopenPoolingMax)
                ? MLO_POOLING_OP_MAX
                : ((pool_d.GetMode() == miopenPoolingAverage) ? MLO_POOLING_OP_AVE
                                                              : MLO_POOLING_OP_AVE_INCLUSIVE);

        auto build_params = KernelBuildParameters{
            {"MLO_POOLING_OP_ID", pooling_method},
            {"MLO_POOLING_KERNEL_SZ1", pool_d.lens[0]},
            {"MLO_POOLING_STRIDE1", pool_d.strides[0]},
            {"MLO_POOLING_KERNEL_SZ0", pool_d.lens[1]},
            {"MLO_POOLING_STRIDE0", pool_d.strides[1]},
            {"MLO_POOLING_N_HORIZ_OUT_PIX", launch->pix_x},
            {"MLO_POOLING_N_VERT_OUT_PIX", launch->pix_y},
            {"MLO_POOLING_GROUP_SZ0", launch->local[0]},
            {"MLO_POOLING_GROUP_SZ1", launch->local[1]},
            {"MLO_POOLING_INDEX_TYPE", get_pooling_index_type_name(pool_d.GetIndexType())},
        };

        if(problem.SaveIndex())
        {
            build_params << KernelBuildParameters{
                {"MLO_POOLING_SAVE_INDEX"},
                {"USE_IMG_INDEX", (wsp_index == miopenPoolingWorkspaceIndexImage ? 1 : 0)},
            };
        }
        if(launch->linear_grid)
            build_params << KernelBuildParameters{{"MLO_POOLING_LINEAR_GRID", 1}};

        build_params << GetDataTypeKBP(problem.GetXDesc().GetType(),
                                       context.GetStream().GetDeviceName());

        kernel.comp_options = build_params.GenerateFor(kbp::HIP{});

        kernel.l_wk.assign(launch->local.begin(), launch->local.end());
        kernel.g_wk.assign(launch->global.begin(), launch->global.end());

        result.construction_params.push_back(std::move(kernel));
    }

    result.invoker_factory = [n_x_tiles = launch->tiles_x,
                              n_y_tiles = launch->tiles_y](const std::vector<Kernel>& kernels) {
        return [=](const Handle& handle_, const AnyInvokeParams& raw_params) {
            decltype(auto) kernel = handle_.Run(kernels.front());
            decltype(auto) params = raw_params.CastTo<miopen::pooling::FwdInvokeParams>();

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
    const ExecutionContext& context, const miopen::pooling::ProblemDescription& problem) const
{
    if(const auto config = FindPooling2dConfig<PerformanceConfigPooling2dForward>(context, problem))
        return *config;
    MIOPEN_THROW(miopenStatusNotImplemented, "No legal PoolingForward2d launch configuration");
}

PerformanceConfigPooling2dForward
PoolingForward2d::Search(const ExecutionContext& context,
                         const miopen::pooling::ProblemDescription& problem,
                         const AnyInvokeParams& invoke_context) const
{
    return GenericSearch(*this, context, problem, invoke_context);
}

} // namespace pooling

} // namespace solver

} // namespace miopen
