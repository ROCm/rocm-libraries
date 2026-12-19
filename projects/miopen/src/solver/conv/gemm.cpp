// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/conv/solvers.hpp>

#include <miopen/algorithm.hpp>
#include <miopen/gemm_v2.hpp>
#include <miopen/handle.hpp>
#include <miopen/kernel.hpp>
#include <miopen/tensor.hpp>
#include <miopen/tensor_ops.hpp>
#include <miopen/util.hpp>
#include <miopen/conv/data_invoke_params.hpp>
#include <miopen/solver/gemm_common.hpp>
#include <miopen/env.hpp>

#include <array>
#include <ranges>
#include <set>

MIOPEN_DECLARE_ENV_VAR_UINT64(MIOPEN_DEBUG_CONV_GEMM_FWD_REST_CHUNK_MAX_BYTES, 536870912)

namespace miopen {
namespace solver {
namespace conv {

using ProblemDescription = miopen::conv::ProblemDescription;

bool GemmFwdBase::IsApplicable(const ExecutionContext& ctx, const ProblemDescription& problem) const
{

#if MIOPEN_USE_GEMM
    if(!problem.AllTensorsDimsFitIntoInt())
        return false;

    const auto& xDesc = problem.GetIn();
    const auto& wDesc = problem.GetWeights();
    const auto& yDesc = problem.GetOut();

    // rocBlas needs the output to be 32-bit always
    if(xDesc.GetType() == miopenInt8 &&
       (wDesc.GetType() != miopenInt8 ||
        (yDesc.GetType() != miopenFloat && yDesc.GetType() != miopenInt32)))
        return false;

    const auto rblas_fp8_supported = IsFP8Supported(ctx.GetStream().GetDeviceName());
    if(problem.IsTensorsCasted())
    {
        if(!rblas_fp8_supported)
        {
            MIOPEN_LOG_I2("GEMM not supported with casted tensors on this GPU architecture");
            return false;
        }
        if(xDesc.GetCastType() && wDesc.GetCastType())
        {
            const auto x_cast_type = xDesc.GetCastType();
            const auto w_cast_type = wDesc.GetCastType();
            if(x_cast_type != miopenFloat8_fnuz && x_cast_type != miopenBFloat8_fnuz)
            {
                MIOPEN_LOG_W("Casting is only supported for the miopenFloat8_fnuz and "
                             "miopenBFloat8_fnuz data types");
                return false;
            }
            if(w_cast_type != miopenFloat8_fnuz && w_cast_type != miopenBFloat8_fnuz)
            {
                MIOPEN_LOG_W("Casting is only supported for the miopenFloat8_fnuz and "
                             "miopenBFloat8_fnuz data types");
                return false;
            }
        }
        else
        {
            MIOPEN_LOG_I("Both the input and weights tensors need to be casted");
            return false;
        }
    }
    if(problem.IsFp8() && !rblas_fp8_supported)
    {
        MIOPEN_LOG_I2("GEMM not applicable for F8 on this GPU architecture");
        return false;
    }

    if(problem.HasNonPackedTensors())
        return false;

    // Layout is asserted by the derived solvers that need it.
    return problem.IsDirectionForward() &&
           !(gemm::IsAnyBufferBf16(xDesc, yDesc, wDesc) && !gemm::IsBf16Supported) &&
           !(gemm::IsAnyBufferFp16(xDesc, yDesc, wDesc) && !gemm::IsFp16Supported);
#else
    std::ignore = ctx;
    std::ignore = problem;
    return false;
#endif
};

float GemmFwdBase::GetWti(const ExecutionContext&, const ProblemDescription& problem) const
{
    decltype(auto) conv  = problem.GetConv();
    decltype(auto) wDesc = problem.GetWeights();
    decltype(auto) xDesc = problem.GetIn();
    decltype(auto) yDesc = problem.GetOut();

    int n_transpose_NCHW2CNHW    = 0;
    int n_transpose_CNHW2NCHW    = 0;
    int n_gemm_strided_batched   = 1; // not strided-batched by default
    int n_gemm_runs              = 1;
    int n_transpose_packed_MN2NM = 0;
    int n_CastTensor             = 0;
    int n_Im2ColGPU              = 0;

    std::size_t in_n, in_c;
    std::tie(in_n, in_c)    = tie_pick<0, 1>()(xDesc.GetLengths());
    std::size_t spatial_dim = conv.GetSpatialDimension();
    auto wei_spatial = wDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);

    // Use transpose path 1x1, stride=2
    if(conv.GetSpatialDimension() == 2 &&
       miopen::all_of(wei_spatial, [](auto v) { return v == 1; }) &&
       miopen::all_of(conv.GetConvPads(), [](auto v) { return v == 0; }) &&
       miopen::all_of(conv.GetConvStrides(), [](auto v) { return v == 2; }))
    {
        n_transpose_NCHW2CNHW = 1;
        if(wDesc.GetType() == miopenInt8)
            n_transpose_packed_MN2NM = 1;
        n_gemm_strided_batched = conv.group_count;
        n_transpose_CNHW2NCHW  = 1;
        if(wDesc.GetType() == miopenInt8 && yDesc.GetType() != miopenInt32)
            n_CastTensor = 1;
    }
    // 1x1_stride=1 with GEMM and zero workspace
    else if(miopen::all_of(wei_spatial, [](auto v) { return v == 1; }) &&
            miopen::all_of(conv.GetConvPads(), [](auto v) { return v == 0; }) &&
            miopen::all_of(conv.GetConvStrides(), [](auto v) { return v == 1; }))
    {

        if(wDesc.GetType() == miopenInt8)
        {
            n_transpose_packed_MN2NM = in_n;
            n_gemm_runs              = in_n;
        }
        else if(problem.IsLayoutNHWC() && conv.group_count == 1)
        {
            // Channel-last collapses the batch into M, so this is one unbatched GEMM.
            n_gemm_runs            = 1;
            n_gemm_strided_batched = 1;
        }
        else
        {
            n_gemm_strided_batched = conv.group_count;
            n_gemm_runs            = in_n;
        }
        if(wDesc.GetType() == miopenInt8 && yDesc.GetType() != miopenInt32)
            n_CastTensor = 1;
    }
    // Point-output fwd path with stride==filter can run one strided-batched GEMM.
    else if(miopen::conv::IsFwdDataPointOutputStrideEqFilter(problem) &&
            wDesc.GetType() != miopenInt8)
    {
        n_gemm_runs            = 1;
        n_gemm_strided_batched = static_cast<int>(in_n);
    }
    else // not 1x1
    {
        n_Im2ColGPU = in_n;
        if(wDesc.GetType() == miopenInt8)
            n_transpose_packed_MN2NM = in_n;
        n_gemm_strided_batched = conv.group_count;
        n_gemm_runs            = in_n;
        if(wDesc.GetType() == miopenInt8 && yDesc.GetType() != miopenInt32)
            n_CastTensor = 1;
    }

    auto wti = 1.0;
    wti *= gemm::SlowdownFactor(n_transpose_NCHW2CNHW, 0.7, 0.9);
    wti *= gemm::SlowdownFactor(n_transpose_CNHW2NCHW, 0.7, 0.9);
    wti *= gemm::SlowdownFactor(n_gemm_runs, 0.9, 0.9);
    wti *= gemm::SlowdownFactor(n_gemm_strided_batched, 1.0, 0.95);
    wti *= gemm::SlowdownFactor(n_transpose_packed_MN2NM, 0.7, 0.9);
    wti *= gemm::SlowdownFactor(n_CastTensor, 0.95, 0.9);
    wti *= gemm::SlowdownFactor(n_Im2ColGPU, 0.4, 0.8);
    return wti;
}

size_t GemmFwd1x1_0_2::GetWorkspaceSize(const ExecutionContext& context,
                                        const ProblemDescription& problem) const
{
#if MIOPEN_USE_GEMM
    decltype(auto) handle = context.GetStream();
    decltype(auto) conv   = problem.GetConv();
    decltype(auto) xDesc  = problem.GetIn();
    decltype(auto) yDesc  = problem.GetOut();

    std::size_t in_n, in_c;
    std::tie(in_n, in_c) = miopen::tie_pick<0, 1>{}(xDesc.GetLengths());

    const auto out_spatial =
        yDesc.GetLengths() | std::views::drop(2) | std::views::take(conv.GetSpatialDimension());

    const auto x_t_size = in_n * in_c * (xDesc.GetType() == miopenInt8 ? 2 : 1) *
                          std::accumulate(out_spatial.begin(),
                                          out_spatial.end(),
                                          std::size_t(1),
                                          std::multiplies<std::size_t>()) *
                          GetTypeSize(xDesc.GetType());

    const auto y_t_size   = yDesc.GetElementSize() * GetTypeSize(yDesc.GetType());
    const auto gemm_trans = x_t_size + y_t_size;

    if(gemm_trans > handle.GetMaxMemoryAllocSize())
    {
        MIOPEN_LOG_I2("GemmFwd1x1_0_2:" << gemm_trans << " > " << handle.GetMaxMemoryAllocSize());
        return 0;
    }
    return gemm_trans;
#else
    std::ignore = context;
    std::ignore = problem;
    return 0;
#endif
}

bool GemmFwd1x1_0_2::IsSlow(const ExecutionContext& context,
                            const ProblemDescription& problem) const
{
    const std::string& arch        = context.GetStream().GetDeviceName();
    const std::set<std::string> mi = {"gfx942", "gfx955"};
    const bool is_mi               = mi.find(arch) != mi.end();
    const bool is_gfx11            = StartsWith(arch, "gfx110") || StartsWith(arch, "gfx115");
    const bool is_gfx117           = StartsWith(arch, "gfx117");
    const bool is_gfx12            = StartsWith(arch, "gfx12");

    auto s                      = problem.GetOutHeight() * problem.GetOutWidth();
    auto c                      = problem.GetInChannels() + problem.GetOutChannels();
    auto g                      = problem.GetGroupCount();
    auto channels_per_group     = c / g;
    auto spatial_work_per_group = s * channels_per_group;

    if(is_gfx11 || is_gfx12 || is_gfx117)
    {
        return false;
    }
    else if(is_mi)
    {
        // PRIMARY: Extreme low CPG detection
        // SWPG < 150k: Low spatial-channel work
        // CPG < 48: Extremely low channels per group (critical discriminator)
        if(spatial_work_per_group < 150000 && channels_per_group < 48)
            return true;
    }

    return false;
}

bool GemmFwd1x1_0_2::IsApplicable(const ExecutionContext& context,
                                  const ProblemDescription& problem) const
{
#if MIOPEN_USE_GEMM
    if(!GemmFwdBase::IsApplicable(context, problem))
        return false;

    if(!problem.IsLayoutDefault())
        return false;
    decltype(auto) conv  = problem.GetConv();
    decltype(auto) wDesc = problem.GetWeights();

    const auto spatial_dim = conv.GetSpatialDimension();
    const auto wei_spatial =
        wDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);

    // The CNHW transpose kernels this path relies on are not layout agnostic.
    return problem.IsLayoutDefault() && conv.GetSpatialDimension() == 2 &&
           miopen::all_of(wei_spatial, [](auto v) { return v == 1; }) &&
           miopen::all_of(conv.GetConvPads(), [](auto v) { return v == 0; }) &&
           miopen::all_of(conv.GetConvStrides(), [](auto v) { return v == 2; }) &&
           GetWorkspaceSize(context, problem) > 0;
#else
    std::ignore = context;
    std::ignore = problem;
    return false;
#endif
}

ConvSolution GemmFwd1x1_0_2::GetSolution(const ExecutionContext& context,
                                         const ProblemDescription& problem) const
{
#if MIOPEN_USE_GEMM
    decltype(auto) conv  = problem.GetConv();
    decltype(auto) xDesc = problem.GetIn();
    decltype(auto) wDesc = problem.GetWeights();
    decltype(auto) yDesc = problem.GetOut();

    const GemmDescriptor tmp_gemm_desc = [&]() {
        auto tmp          = conv.group_count > 1
                                ? CreateGemmDescriptorGroupConvCNHWFwd(wDesc, xDesc, yDesc, conv.group_count)
                                : CreateGemmDescriptorConvCNHWFwd(wDesc, xDesc, yDesc);
        tmp.deterministic = problem.GetConv().attribute.deterministic;
        if(problem.IsTensorsCasted())
        {
            // IsApplicable ensures that both are casted
            if(xDesc.GetCastType())
                tmp.a_cast_type = *wDesc.GetCastType();
            if(wDesc.GetCastType())
                tmp.b_cast_type = *xDesc.GetCastType();
        }
        tmp.conv_attributes = problem.GetConv().attribute;
        return tmp;
    }();

    const auto workspace_req = GetWorkspaceSize(context, problem);

    const std::size_t spatial_dim = conv.GetSpatialDimension();
    const auto in_spatial_ =
        xDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);
    const auto out_spatial_ =
        yDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);
    const auto in_spatial  = std::vector<std::size_t>(in_spatial_.begin(), in_spatial_.end());
    const auto out_spatial = std::vector<std::size_t>(out_spatial_.begin(), out_spatial_.end());

    std::size_t in_n, in_c;
    std::tie(in_n, in_c) = tie_pick<0, 1>()(xDesc.GetLengths());

    const std::size_t wei_k = wDesc.GetLengths()[0];

    auto solution         = ConvSolution{miopenStatusSuccess};
    solution.workspace_sz = workspace_req;

    const auto group_count  = conv.group_count;
    const auto lowp_quant   = conv.lowp_quant;
    const auto conv_strides = conv.GetConvStrides();

    solution.invoker_factory = [=](const std::vector<Kernel>&) {
        const std::size_t out_spatial_size = std::accumulate(
            out_spatial.begin(), out_spatial.end(), std::size_t(1), std::multiplies<std::size_t>());

        return [=](const Handle& handle, const AnyInvokeParams& primitive_params) {
            float time_gemm          = 0;
            const auto& conv_params  = primitive_params.CastTo<miopen::conv::DataInvokeParams>();
            const auto& workSpace    = conv_params.workSpace;
            const auto workSpaceSize = conv_params.workSpaceSize;
            const auto x             = conv_params.tensors.in;
            const auto w             = conv_params.tensors.w;
            const auto y             = conv_params.tensors.out;

            if((workSpace == nullptr && workspace_req > 0) || workSpaceSize < workspace_req)
            {
                MIOPEN_THROW("Not enough workspace for GEMM (" + std::to_string(workSpaceSize) +
                             " provided, " + std::to_string(workspace_req) + " required)");
            }

            const std::string name = group_count > 1 ? "groupconv" : "convolution";
            MIOPEN_LOG_FUNCTION(name + ", 1x1 u2xv2");

            // y = CNHW2NCHW(w * NCHW2CNHW(x))
            transpose_NCHW2CNHW(handle,
                                in_n,
                                in_c,
                                in_spatial[0],
                                in_spatial[1],
                                out_spatial[0],
                                out_spatial[1],
                                x,
                                workSpace,
                                0,
                                0,
                                conv_strides[0],
                                conv_strides[1],
                                xDesc.GetType());
            if(handle.IsProfilingEnabled())
                time_gemm = handle.GetKernelTime();

            std::size_t x_t_size = in_n * in_c * out_spatial_size;

            std::size_t wksp_offset = 0;
            if(wDesc.GetType() == miopenInt8)
            {
                wksp_offset = x_t_size;
                transpose_packed_MN2NM(handle,
                                       in_c,
                                       static_cast<int>(in_n * out_spatial_size),
                                       0,
                                       wksp_offset,
                                       workSpace,
                                       workSpace,
                                       xDesc.GetType());

                if(handle.IsProfilingEnabled())
                    time_gemm += handle.GetKernelTime();

                x_t_size *= 2;
            }

            if(wDesc.GetType() == miopenInt8)
            {
                const auto xts = GetTypeSize(xDesc.GetType());
                if(xts > 0)
                {
                    const auto yts_div_xts = GetTypeSize(yDesc.GetType()) / xts;
                    if(yts_div_xts > 0)
                        x_t_size /= yts_div_xts;
                }
            }

            miopenStatus_t gemm_status;
            auto gemm_desc = [&]() {
                auto tmp            = tmp_gemm_desc;
                tmp.gfx90a_alt_impl = conv_params.gfx90aFp16alt;
                return tmp;
            }();

            if(group_count > 1)
            {
                gemm_status = CallGemmStridedBatched(handle,
                                                     gemm_desc,
                                                     w,
                                                     0,
                                                     workSpace,
                                                     0,
                                                     workSpace,
                                                     x_t_size,
                                                     GemmBackend_t::rocblas);
            }
            else
            {
                // tensors.y = CNHW2NCHW(tensors.w * NCHW2CNHW(tensors.x))
                gemm_status = CallGemm(handle,
                                       gemm_desc,
                                       w,
                                       0,
                                       workSpace,
                                       wksp_offset,
                                       workSpace,
                                       x_t_size,
                                       GemmBackend_t::rocblas);
            }

            if(gemm_status != miopenStatusSuccess)
                MIOPEN_THROW("GEMM execution failure");

            if(handle.IsProfilingEnabled())
                time_gemm += handle.GetKernelTime();

            transpose_CNHW2NCHW(handle,
                                in_n,
                                wei_k,
                                out_spatial[0],
                                out_spatial[1],
                                out_spatial[0],
                                out_spatial[1],
                                workSpace,
                                y,
                                x_t_size,
                                0,
                                1,
                                1,
                                yDesc.GetType());
            if(handle.IsProfilingEnabled())
                time_gemm += handle.GetKernelTime();

            if(wDesc.GetType() == miopenInt8 && yDesc.GetType() != miopenInt32)
            {
                TensorDescriptor ygemmDesc(miopenInt32, yDesc.GetLengths(), yDesc.GetStrides());

                CastTensor(handle, &lowp_quant, true, ygemmDesc, y, yDesc, y, 0, 0);
                if(handle.IsProfilingEnabled())
                    time_gemm += handle.GetKernelTime();
            }

            if(handle.IsProfilingEnabled())
            {
                handle.ResetKernelTime();
                handle.AccumKernelTime(time_gemm);
            }
        };
    };

    return solution;
#else
    std::ignore = context;
    std::ignore = problem;
    return ConvSolution{miopenStatus_t::miopenStatusUnsupportedOp};
#endif
}

size_t GemmFwd1x1_0_1_int8::GetWorkspaceSize(const ExecutionContext& context,
                                             const ProblemDescription& problem) const
{
#if MIOPEN_USE_GEMM
    decltype(auto) handle = context.GetStream();
    decltype(auto) conv   = problem.GetConv();
    decltype(auto) wDesc  = problem.GetWeights();
    decltype(auto) yDesc  = problem.GetOut();

    const auto spatial_dim = conv.GetSpatialDimension();
    const auto wei_spatial =
        wDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);
    const auto out_spatial =
        yDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);
    const auto wei_c = wDesc.GetLengths()[1];

    const auto ws_size = wei_c *
                         std::accumulate(wei_spatial.begin(),
                                         wei_spatial.end(),
                                         std::size_t(1),
                                         std::multiplies<std::size_t>()) *
                         std::accumulate(out_spatial.begin(),
                                         out_spatial.end(),
                                         std::size_t(1),
                                         std::multiplies<std::size_t>()) *
                         GetTypeSize(wDesc.GetType()) * conv.group_count;

    if(ws_size > handle.GetMaxMemoryAllocSize())
    {
        MIOPEN_LOG_I2("GemmFwd1x1_0_1_int8:" << ws_size << " > " << handle.GetMaxMemoryAllocSize());
        return 0;
    }
    return ws_size;
#else
    std::ignore = context;
    std::ignore = problem;
    return 0;
#endif
}

bool GemmFwd1x1_0_1_int8::IsApplicable(const ExecutionContext& context,
                                       const ProblemDescription& problem) const
{
#if MIOPEN_USE_GEMM
    if(!GemmFwdBase::IsApplicable(context, problem))
        return false;

    if(!problem.IsLayoutDefault())
        return false;

    decltype(auto) conv  = problem.GetConv();
    decltype(auto) wDesc = problem.GetWeights();

    const auto spatial_dim = conv.GetSpatialDimension();
    const auto wei_spatial =
        wDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);
    if(problem.IsTensorsCasted() || problem.IsFp8() || problem.IsBfp8())
        return false;

    // transpose_packed_MN2NM below indexes x channel-major, so this path needs NCHW.
    return problem.IsLayoutDefault() &&
           miopen::all_of(wei_spatial, [](auto v) { return v == 1; }) &&
           miopen::all_of(conv.GetConvPads(), [](auto v) { return v == 0; }) &&
           miopen::all_of(conv.GetConvStrides(), [](auto v) { return v == 1; }) &&
           wDesc.GetType() == miopenInt8 && conv.group_count == 1 &&
           GetWorkspaceSize(context, problem) > 0;
#else
    std::ignore = context;
    std::ignore = problem;
    return false;
#endif
}

ConvSolution GemmFwd1x1_0_1_int8::GetSolution(const ExecutionContext& context,
                                              const ProblemDescription& problem) const
{
#if MIOPEN_USE_GEMM
    decltype(auto) conv  = problem.GetConv();
    decltype(auto) xDesc = problem.GetIn();
    decltype(auto) wDesc = problem.GetWeights();
    decltype(auto) yDesc = problem.GetOut();

    std::size_t in_n, in_c;
    std::tie(in_n, in_c) = tie_pick<0, 1>()(xDesc.GetLengths());

    const std::size_t wei_k       = wDesc.GetLengths()[0];
    const std::size_t spatial_dim = conv.GetSpatialDimension();

    // This ones do not store data directly, so they should be copied to vectors for invokers.
    const auto in_spatial_ =
        xDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);
    const auto out_spatial_ =
        yDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);

    const auto in_spatial  = std::vector<std::size_t>(in_spatial_.begin(), in_spatial_.end());
    const auto out_spatial = std::vector<std::size_t>(out_spatial_.begin(), out_spatial_.end());

    const auto workspace_req = GetWorkspaceSize(context, problem);

    auto solution         = ConvSolution{miopenStatusSuccess};
    solution.workspace_sz = workspace_req;

    TensorDescriptor ygemmDesc(miopenInt32, yDesc.GetLengths(), yDesc.GetStrides());
    const GemmDescriptor tmp_gemm_desc = [&]() {
        auto tmp          = CreateGemmDescriptorConvFwd(problem);
        tmp.deterministic = problem.GetConv().attribute.deterministic;
        if(problem.IsTensorsCasted())
        {
            // IsApplicable ensures that both are casted
            if(xDesc.GetCastType())
                tmp.a_cast_type = *xDesc.GetCastType();
            if(wDesc.GetCastType())
                tmp.b_cast_type = *wDesc.GetCastType();
        }
        tmp.conv_attributes = problem.GetConv().attribute;
        return tmp;
    }();
    const auto x_type     = xDesc.GetType();
    const auto lowp_quant = conv.lowp_quant;

    solution.invoker_factory = [=](const std::vector<Kernel>&) {
        const std::size_t in_spatial_size = std::accumulate(
            in_spatial.begin(), in_spatial.end(), std::size_t(1), std::multiplies<std::size_t>());

        const std::size_t out_spatial_size = std::accumulate(
            out_spatial.begin(), out_spatial.end(), std::size_t(1), std::multiplies<std::size_t>());

        return [=](const Handle& handle, const AnyInvokeParams& primitive_params) {
            const auto& conv_params  = primitive_params.CastTo<miopen::conv::DataInvokeParams>();
            const auto& workSpace    = conv_params.workSpace;
            const auto workSpaceSize = conv_params.workSpaceSize;
            const auto x             = conv_params.tensors.in;
            const auto w             = conv_params.tensors.w;
            const auto y             = conv_params.tensors.out;

            MIOPEN_LOG_FUNCTION("convolution, 1x1");

            if((workSpace == nullptr && workspace_req > 0) || workSpaceSize < workspace_req)
            {
                MIOPEN_THROW("Not enough workspace for GEMM (" + std::to_string(workSpaceSize) +
                             " provided, " + std::to_string(workspace_req) + " required)");
            }

            // y = w * x
            miopenStatus_t gemm_status = miopenStatusNotInitialized;
            float time                 = 0;
            const auto gemm_desc       = [&]() {
                auto tmp            = tmp_gemm_desc;
                tmp.gfx90a_alt_impl = conv_params.gfx90aFp16alt;
                return tmp;
            }();
            for(std::size_t i = 0; i < in_n; i++)
            {
                std::size_t out_offset = i * wei_k * out_spatial_size;

                std::size_t in_offset = i * in_c * in_spatial_size;

                transpose_packed_MN2NM(
                    handle, in_c, in_spatial_size, in_offset, 0, x, workSpace, x_type);
                if(handle.IsProfilingEnabled())
                    time += handle.GetKernelTime();

                gemm_status = CallGemm(
                    handle, gemm_desc, w, 0, workSpace, 0, y, out_offset, GemmBackend_t::rocblas);

                if(gemm_status != miopenStatusSuccess)
                    MIOPEN_THROW("GEMM execution failure");

                if(handle.IsProfilingEnabled())
                    time += handle.GetKernelTime();
            }

            CastTensor(
                handle, &lowp_quant, true, ygemmDesc, y, conv_params.tensors.outDesc, y, 0, 0);

            if(handle.IsProfilingEnabled())
            {
                time += handle.GetKernelTime();
                handle.ResetKernelTime();
                handle.AccumKernelTime(time);
            }
        };
    };

    return solution;
#else
    std::ignore = context;
    std::ignore = problem;
    return ConvSolution{miopenStatus_t::miopenStatusUnsupportedOp};
#endif
}

size_t GemmFwd1x1_0_1::GetWorkspaceSize(const ExecutionContext&, const ProblemDescription&) const
{
    return 0;
}

bool GemmFwd1x1_0_1::IsSlow(const ExecutionContext& context,
                            const ProblemDescription& problem) const
{
    const std::string& arch        = context.GetStream().GetDeviceName();
    const std::set<std::string> mi = {"gfx942", "gfx955"};
    const bool is_mi               = mi.find(arch) != mi.end();
    const bool is_gfx11            = StartsWith(arch, "gfx110") || StartsWith(arch, "gfx115");
    const bool is_gfx117           = StartsWith(arch, "gfx117");
    const bool is_gfx12            = StartsWith(arch, "gfx12");

    auto s                      = problem.GetOutHeight() * problem.GetOutWidth();
    auto c                      = problem.GetInChannels() + problem.GetOutChannels();
    auto g                      = problem.GetGroupCount();
    auto channels_per_group     = c / g;
    auto spatial_work_per_group = s * channels_per_group;

    if(is_gfx11 || is_gfx12 || is_gfx117)
    {
        return false;
    }
    else if(is_mi)
    {
        // PRIMARY: Memory-bound small problem detection
        // SWPG < 200k: Low spatial-channel work (memory-bound)
        // CPG < 704: Moderate channels (poor reuse)
        if(spatial_work_per_group < 200000 && channels_per_group < 704)
            return true;
    }

    return false;
}

bool GemmFwd1x1_0_1::IsApplicable(const ExecutionContext& context,
                                  const ProblemDescription& problem) const
{
#if MIOPEN_USE_GEMM
    if(!GemmFwdBase::IsApplicable(context, problem))
        return false;

    decltype(auto) conv  = problem.GetConv();
    decltype(auto) wDesc = problem.GetWeights();

    // This solver accepts NHWC only for single-group problems with no cast or f8 types.
    //
    // The NHWC branch of GetSolution calls hipBLASLt, whose wrapper dispatches on
    // gemm_desc.dataType alone and never reads a_cast_type or b_cast_type, and which throws
    // for f8 on every architecture except gfx942. Grouped NHWC has no branch there at all.
    const auto nhwc_supported = problem.IsLayoutNHWC() && conv.group_count == 1 &&
                                !problem.IsTensorsCasted() && !problem.IsFp8() && !problem.IsBfp8();
    if(!(problem.IsLayoutDefault() || nhwc_supported))
        return false;

    const auto spatial_dim = conv.GetSpatialDimension();
    const auto wei_spatial =
        wDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);

    return miopen::all_of(wei_spatial, [](auto v) { return v == 1; }) &&
           miopen::all_of(conv.GetConvPads(), [](auto v) { return v == 0; }) &&
           miopen::all_of(conv.GetConvStrides(), [](auto v) { return v == 1; }) &&
           wDesc.GetType() != miopenInt8;
#else
    std::ignore = context;
    std::ignore = problem;
    return false;
#endif
}

ConvSolution GemmFwd1x1_0_1::GetSolution(const ExecutionContext& context,
                                         const ProblemDescription& problem) const
{
#if MIOPEN_USE_GEMM
    std::ignore          = context;
    decltype(auto) conv  = problem.GetConv();
    decltype(auto) xDesc = problem.GetIn();
    decltype(auto) wDesc = problem.GetWeights();
    decltype(auto) yDesc = problem.GetOut();

    std::size_t in_n, in_c;
    std::tie(in_n, in_c) = tie_pick<0, 1>()(xDesc.GetLengths());

    const std::size_t wei_k       = wDesc.GetLengths()[0];
    const std::size_t spatial_dim = conv.GetSpatialDimension();

    // This ones do not store data directly, so they should be copied to vectors for invokers.
    const auto& in_spatial =
        xDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);
    const auto& out_spatial =
        yDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);

    auto solution = ConvSolution{miopenStatusSuccess};

    const auto group_count = conv.group_count;

    if(problem.IsLayoutNHWC())
    {
        // y[N*spatial, K] = x[N*spatial, C] * w^T[C, K]. The factory supplies k = C and the
        // data type; the rest of the shape is channel-last specific.
        const std::size_t out_spatial_size = std::accumulate(
            out_spatial.begin(), out_spatial.end(), std::size_t(1), std::multiplies<std::size_t>());

        const GemmDescriptor tmp_gemm_desc = [&]() {
            auto tmp            = CreateGemmDescriptorConvFwd(problem);
            tmp.deterministic   = problem.GetConv().attribute.deterministic;
            tmp.conv_attributes = problem.GetConv().attribute;
            tmp.batch_count     = 1;
            tmp.strideA         = 0;
            tmp.strideB         = 0;
            tmp.strideC         = 0;
            tmp.isColMajor      = false;
            tmp.m               = static_cast<int>(in_n * out_spatial_size);
            tmp.n               = static_cast<int>(wei_k);
            tmp.transA          = false;
            tmp.transB          = true;
            tmp.lda             = tmp.k;
            tmp.ldb             = tmp.k;
            tmp.ldc             = tmp.n;
            return tmp;
        }();

        solution.invoker_factory = [=](const std::vector<Kernel>&) {
            MIOPEN_LOG_FUNCTION("convolution, 1x1 channel-last");

            return [=](const Handle& handle, const AnyInvokeParams& primitive_params) {
                decltype(auto) conv_params =
                    primitive_params.CastTo<miopen::conv::DataInvokeParams>();
                const auto& tensors = conv_params.tensors;

                const auto gemm_desc = [&]() {
                    auto tmp            = tmp_gemm_desc;
                    tmp.gfx90a_alt_impl = conv_params.gfx90aFp16alt;
                    return tmp;
                }();

                constexpr auto backend =
#if MIOPEN_USE_HIPBLASLT
                    GemmBackend_t::hipblaslt;
#else
                    GemmBackend_t::rocblas;
#endif

                const auto gemm_status = CallGemm(
                    handle, gemm_desc, tensors.in, 0, tensors.w, 0, tensors.out, 0, backend);

                if(gemm_status != miopenStatusSuccess)
                    MIOPEN_THROW("GEMM execution failure");
            };
        };
    }
    else if(group_count > 1)
    {
        const GemmDescriptor tmp_gemm_desc = [&]() {
            auto tmp          = CreateGemmDescriptorGroupConvFwd(problem);
            tmp.deterministic = problem.GetConv().attribute.deterministic;
            if(problem.IsTensorsCasted())
            {
                // IsApplicable ensures that both are casted
                if(xDesc.GetCastType())
                    tmp.a_cast_type = *wDesc.GetCastType();
                if(wDesc.GetCastType())
                    tmp.b_cast_type = *xDesc.GetCastType();
            }
            tmp.conv_attributes = problem.GetConv().attribute;
            return tmp;
        }();

        const std::size_t in_spatial_size = std::accumulate(
            in_spatial.begin(), in_spatial.end(), std::size_t(1), std::multiplies<std::size_t>());

        const std::size_t out_spatial_size = std::accumulate(
            out_spatial.begin(), out_spatial.end(), std::size_t(1), std::multiplies<std::size_t>());

        solution.invoker_factory = [=](const std::vector<Kernel>&) {
            MIOPEN_LOG_FUNCTION("groupconv, 1x1");

            return [=](const Handle& handle, const AnyInvokeParams& primitive_params) {
                float time_gemm         = 0;
                const auto& conv_params = primitive_params.CastTo<miopen::conv::DataInvokeParams>();
                const auto x            = conv_params.tensors.in;
                const auto w            = conv_params.tensors.w;
                const auto y            = conv_params.tensors.out;

                // y = w * x
                miopenStatus_t gemm_status = miopenStatusNotInitialized;

                const auto runs = group_count <= 1 ? 1 : in_n;

                const auto gemm_desc = [&]() {
                    auto tmp            = tmp_gemm_desc;
                    tmp.gfx90a_alt_impl = conv_params.gfx90aFp16alt;
                    return tmp;
                }();
                for(std::size_t i = 0; i < runs; i++)
                {
                    std::size_t out_offset = i * wei_k * out_spatial_size;
                    std::size_t in_offset  = i * in_c * in_spatial_size;

                    gemm_status = CallGemmStridedBatched(handle,
                                                         gemm_desc,
                                                         w,
                                                         0,
                                                         x,
                                                         in_offset,
                                                         y,
                                                         out_offset,
                                                         GemmBackend_t::rocblas);

                    if(gemm_status != miopenStatusSuccess)
                        MIOPEN_THROW("GEMM execution failure");

                    if(handle.IsProfilingEnabled())
                        time_gemm += handle.GetKernelTime();
                }

                if(handle.IsProfilingEnabled())
                {
                    handle.ResetKernelTime();
                    handle.AccumKernelTime(time_gemm);
                }
            };
        };
    }
    else
    {
        // tensors.y = tensors.w * tensors.x
        const GemmDescriptor tmp_gemm_desc = [&]() {
            auto tmp          = CreateGemmStridedBatchedDescriptorConv1x1Fwd(wDesc, xDesc, yDesc);
            tmp.deterministic = problem.GetConv().attribute.deterministic;
            if(problem.IsTensorsCasted())
            {
                // IsApplicable ensures that both are casted
                if(xDesc.GetCastType())
                    tmp.a_cast_type = *wDesc.GetCastType();
                if(wDesc.GetCastType())
                    tmp.b_cast_type = *xDesc.GetCastType();
            }
            tmp.conv_attributes = problem.GetConv().attribute;
            return tmp;
        }();

        solution.invoker_factory = [=](const std::vector<Kernel>&) {
            MIOPEN_LOG_FUNCTION("convolution, 1x1");

            return [=](const Handle& handle, const AnyInvokeParams& primitive_params) {
                decltype(auto) conv_params =
                    primitive_params.CastTo<miopen::conv::DataInvokeParams>();
                const auto& tensors = conv_params.tensors;
                const auto& x       = tensors.in;
                const auto& w       = tensors.w;
                const auto& y       = tensors.out;

                // tensors.y = tensors.w * tensors.x
                miopenStatus_t gemm_status;
                const auto gemm_desc = [&]() {
                    auto tmp            = tmp_gemm_desc;
                    tmp.gfx90a_alt_impl = conv_params.gfx90aFp16alt;
                    return tmp;
                }();

                gemm_status = CallGemmStridedBatched(
                    handle, gemm_desc, w, 0, x, 0, y, 0, GemmBackend_t::rocblas);

                if(gemm_status != miopenStatusSuccess)
                    MIOPEN_THROW("GEMM execution failure");
            };
        };
    }

    return solution;
#else
    std::ignore = context;
    std::ignore = problem;
    return ConvSolution{miopenStatus_t::miopenStatusUnsupportedOp};
#endif
}

#if MIOPEN_USE_GEMM
namespace {

// Output (depth, height, width) extent of one Im2Col + GEMM piece; a 2D problem has depth 1. An
// NCHW or NCDHW problem whose full Im2Col buffer exceeds the cap runs in pieces that fit it: whole
// depth slices, rows of one slice, or columns of one row (e.g. Conv1d). Each piece is a contiguous
// span of every output channel. Every other problem runs in one piece.
std::array<std::size_t, 3> GemmFwdRestPiece(const ProblemDescription& problem)
{
    decltype(auto) conv  = problem.GetConv();
    decltype(auto) wDesc = problem.GetWeights();
    decltype(auto) yDesc = problem.GetOut();

    const auto spatial_dim = conv.GetSpatialDimension();
    const auto y_lens      = yDesc.GetLengths();
    if(spatial_dim != 2 && spatial_dim != 3)
        return {1, 1, 1};
    const bool is_3d = spatial_dim == 3;
    const auto out_d = is_3d ? y_lens[2] : std::size_t(1);
    const auto out_h = y_lens[is_3d ? 3 : 2];
    const auto out_w = y_lens[is_3d ? 4 : 3];
    if(!problem.IsLayoutDefault() || conv.group_count != 1 || wDesc.GetType() == miopenInt8 ||
       problem.IsTensorsCasted() || problem.IsFp8() || problem.IsBfp8())
        return {out_d, out_h, out_w};
    // Im2d2Col caches the whole input in LDS when a piece fits one 32-wide tile.
    if(!is_3d && out_w <= 32)
        return {out_d, out_h, out_w};

    const auto wei_lens   = wDesc.GetLengths();
    std::size_t col_bytes = wei_lens[1] * wei_lens[2] * wei_lens[3] * GetTypeSize(wDesc.GetType());
    if(is_3d)
        col_bytes *= wei_lens[4];
    const std::size_t row_bytes   = col_bytes * out_w;
    const std::size_t slice_bytes = row_bytes * out_h;
    const std::size_t cap         = env::value(MIOPEN_DEBUG_CONV_GEMM_FWD_REST_CHUNK_MAX_BYTES);
    if(cap == 0 || slice_bytes * out_d <= cap)
        return {out_d, out_h, out_w};
    if(slice_bytes <= cap)
        return {cap / slice_bytes, out_h, out_w};
    if(row_bytes <= cap)
        return {1, cap / row_bytes, out_w};
    const auto cols = cap / col_bytes;
    if(!is_3d && cols <= 32)
        return {1, 1, out_w};
    return {1, 1, std::max<std::size_t>(1, cols)};
}

} // namespace
#endif

size_t GemmFwdRest::GetWorkspaceSize(const ExecutionContext& context,
                                     const ProblemDescription& problem) const
{
#if MIOPEN_USE_GEMM
    decltype(auto) handle = context.GetStream();
    decltype(auto) conv   = problem.GetConv();
    decltype(auto) wDesc  = problem.GetWeights();
    decltype(auto) yDesc  = problem.GetOut();

    if(miopen::conv::IsFwdDataPointOutputStrideEqFilter(problem) && wDesc.GetType() != miopenInt8)
        return 0;

    const auto spatial_dim = conv.GetSpatialDimension();
    const auto wei_spatial =
        wDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);
    const auto out_spatial =
        yDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);
    const auto wei_c = wDesc.GetLengths()[1];

    // Output positions per piece: the full output unless the problem is split.
    auto out_piece = std::accumulate(
        out_spatial.begin(), out_spatial.end(), std::size_t(1), std::multiplies<std::size_t>());
    if(spatial_dim == 2 || spatial_dim == 3)
    {
        const auto [piece_d, piece_h, piece_w] = GemmFwdRestPiece(problem);
        out_piece                              = piece_d * piece_h * piece_w;
    }
    const auto workspace_size = wei_c *
                                std::accumulate(wei_spatial.begin(),
                                                wei_spatial.end(),
                                                std::size_t(1),
                                                std::multiplies<std::size_t>()) *
                                out_piece * GetTypeSize(wDesc.GetType()) * conv.group_count;

    const auto ws_sz = (wDesc.GetType() == miopenInt8 ? 2 * workspace_size : workspace_size);

    if(ws_sz > handle.GetMaxMemoryAllocSize())
    {
        MIOPEN_LOG_I2("GemmFwdRest: " << ws_sz << " > " << handle.GetMaxMemoryAllocSize());
        return 0;
    }
    return ws_sz;
#else
    std::ignore = context;
    std::ignore = problem;
    return 0;
#endif
}

bool GemmFwdRest::IsSlow(const ExecutionContext& context, const ProblemDescription& problem) const
{
    const std::string& arch        = context.GetStream().GetDeviceName();
    const std::set<std::string> mi = {"gfx942", "gfx955"};
    const bool is_mi               = mi.find(arch) != mi.end();
    const bool is_gfx11            = StartsWith(arch, "gfx110") || StartsWith(arch, "gfx115");
    const bool is_gfx117           = StartsWith(arch, "gfx117");
    const bool is_gfx12            = StartsWith(arch, "gfx12");

    auto b                      = problem.GetBatchSize();
    auto s                      = problem.GetOutHeight() * problem.GetOutWidth();
    auto c                      = problem.GetInChannels() + problem.GetOutChannels();
    auto g                      = problem.GetGroupCount();
    auto spatial_per_batch      = s / b;
    auto channels_per_group     = c / g;
    auto spatial_work_per_group = s * channels_per_group;

    if(is_gfx11 || is_gfx12 || is_gfx117)
    {
        // GemmFwdRest - SPB-only filtering
        // Analysis: 63.8% terrible cases - batch fragmentation dominant
        //
        // Terrible cases have high batch (32x) but low SPB (0.07x)
        // This indicates batch fragmentation → poor GPU utilization
        //
        // SPB < 50: Low spatial-per-batch = batch fragmentation
        // Performance: FPR=11-25%, TPR=61-76%, Score=1.37-1.60
        if(spatial_per_batch < 50)
            return true;
    }
    else if(is_mi)
    {
        // PRIMARY: Memory-bound small problem detection
        // SWPG < 2.5M: Low spatial-channel work (memory-bound)
        // CPG < 56: Very low channels (minimal reuse)
        if(spatial_work_per_group < 2500000 && channels_per_group < 56)
            return true;

        // SECONDARY: Batch fragmentation detection
        if(spatial_per_batch < 24.0)
            return true;
    }

    return false;
}

bool GemmFwdRest::IsApplicable(const ExecutionContext& context,
                               const ProblemDescription& problem) const
{
#if MIOPEN_USE_GEMM
    if(!GemmFwdBase::IsApplicable(context, problem))
        return false;

    // A point-output shape is one GEMM with no Im2Col, which stays correct channel-last: a
    // per-batch x slice and a row of w both enumerate C*Z*Y*X, in (z,y,x,c) order instead of
    // (c,z,y,x), so the dot product pairs the same elements. Channel-last is uncasted only.
    if(problem.IsLayoutNHWC() && miopen::conv::IsFwdDataPointOutputStrideEqFilter(problem) &&
       problem.GetWeights().GetType() != miopenInt8 &&
       !(problem.IsTensorsCasted() || problem.IsFp8() || problem.IsBfp8()))
        return true;

    // Todo: This is a rest-of kind of logic. Should be revised later.
    if(GemmFwd1x1_0_1{}.IsApplicable(context, problem))
        return false;
    if(GemmFwd1x1_0_1_int8{}.IsApplicable(context, problem))
        return false;
    if(GemmFwd1x1_0_2{}.IsApplicable(context, problem))
        return false;

    // IsFwdDataPointOutputStrideEqFilter only screens the layout for 2d.
    if(problem.IsLayoutDefault() && miopen::conv::IsFwdDataPointOutputStrideEqFilter(problem) &&
       problem.GetWeights().GetType() != miopenInt8)
        return true;

    if(!(problem.IsLayoutDefault() || problem.IsLayoutNHWC()))
        return false;

    return GetWorkspaceSize(context, problem) > 0;
#else
    std::ignore = context;
    std::ignore = problem;
    return false;
#endif
}

ConvSolution GemmFwdRest::GetSolution(const ExecutionContext& context,
                                      const ProblemDescription& problem) const
{
#if MIOPEN_USE_GEMM
    decltype(auto) conv  = problem.GetConv();
    decltype(auto) xDesc = problem.GetIn();
    decltype(auto) wDesc = problem.GetWeights();
    decltype(auto) yDesc = problem.GetOut();

    std::size_t in_n, in_c;
    std::tie(in_n, in_c) = tie_pick<0, 1>()(xDesc.GetLengths());

    const auto wei_k       = wDesc.GetLengths()[0];
    const auto spatial_dim = conv.GetSpatialDimension();

    const auto workspace_req = GetWorkspaceSize(context, problem);
    const auto use_batched_fwd_point_output =
        miopen::conv::IsFwdDataPointOutputStrideEqFilter(problem) && wDesc.GetType() != miopenInt8;

    auto solution         = ConvSolution{miopenStatusSuccess};
    solution.workspace_sz = workspace_req;

    if(use_batched_fwd_point_output)
    {
        const auto tmp_gemm_desc = [&]() {
            auto tmp            = CreateGemmDescriptorConvFwd(problem);
            tmp.deterministic   = problem.GetConv().attribute.deterministic;
            tmp.conv_attributes = problem.GetConv().attribute;
            if(problem.IsTensorsCasted())
            {
                if(xDesc.GetCastType())
                    tmp.a_cast_type = *wDesc.GetCastType();
                if(wDesc.GetCastType())
                    tmp.b_cast_type = *xDesc.GetCastType();
            }
            return tmp;
        }();

        solution.invoker_factory = [=](const std::vector<Kernel>&) {
            MIOPEN_LOG_FUNCTION("convolution, non 1x1 point-output 3d");
            return [=](const Handle& handle, const AnyInvokeParams& primitive_params) {
                const auto& conv_params = primitive_params.CastTo<miopen::conv::DataInvokeParams>();
                const auto x            = conv_params.tensors.in;
                const auto w            = conv_params.tensors.w;
                const auto y            = conv_params.tensors.out;

                auto gemm_desc = [&]() {
                    auto tmp            = tmp_gemm_desc;
                    tmp.gfx90a_alt_impl = conv_params.gfx90aFp16alt;
                    return tmp;
                }();

                constexpr auto batched_backend =
#if MIOPEN_USE_HIPBLASLT
                    GemmBackend_t::hipblaslt;
#else
                    GemmBackend_t::rocblas;
#endif

                // C[N, K] = A[N, CZYX] * B^T[CZYX, K], where B stores W[K, CZYX].
                gemm_desc.isColMajor  = false;
                gemm_desc.batch_count = 1;
                gemm_desc.strideA     = 0;
                gemm_desc.strideB     = 0;
                gemm_desc.strideC     = 0;
                gemm_desc.m           = static_cast<int>(in_n);
                gemm_desc.n           = static_cast<int>(wei_k);
                gemm_desc.transA      = false;
                gemm_desc.transB      = true;
                gemm_desc.lda         = gemm_desc.k;
                gemm_desc.ldb         = gemm_desc.k;
                gemm_desc.ldc         = gemm_desc.n;
                const auto gemm_status =
                    CallGemm(handle, gemm_desc, x, 0, w, 0, y, 0, batched_backend);
                if(gemm_status != miopenStatusSuccess)
                    MIOPEN_THROW("GEMM execution failure");
            };
        };
        return solution;
    }

    solution.invoker_factory = [=](const std::vector<Kernel>&) {
        const auto tmp_gemm_desc = [&]() {
            auto tmp          = conv.group_count > 1 ? CreateGemmDescriptorGroupConvFwd(problem)
                                                     : CreateGemmDescriptorConvFwd(problem);
            tmp.deterministic = problem.GetConv().attribute.deterministic;
            if(problem.IsTensorsCasted())
            {
                // IsApplicable ensures that both are casted
                if(xDesc.GetCastType())
                    tmp.a_cast_type = *wDesc.GetCastType();
                if(wDesc.GetCastType())
                    tmp.b_cast_type = *xDesc.GetCastType();
            }
            tmp.conv_attributes = problem.GetConv().attribute;
            return tmp;
        }();

        decltype(auto) in_spatial_ =
            xDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);
        decltype(auto) out_spatial_ =
            yDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);
        decltype(auto) wei_spatial_ =
            wDesc.GetLengths() | std::views::drop(2) | std::views::take(spatial_dim);

        const auto in_spatial  = std::vector<std::size_t>(in_spatial_.begin(), in_spatial_.end());
        const auto out_spatial = std::vector<std::size_t>(out_spatial_.begin(), out_spatial_.end());
        const auto wei_spatial = std::vector<std::size_t>(wei_spatial_.begin(), wei_spatial_.end());

        const auto in_spatial_size = std::accumulate(
            in_spatial.begin(), in_spatial.end(), std::size_t(1), std::multiplies<std::size_t>());

        const auto out_spatial_size = std::accumulate(
            out_spatial.begin(), out_spatial.end(), std::size_t(1), std::multiplies<std::size_t>());

        const auto wei_spatial_size = std::accumulate(
            wei_spatial.begin(), wei_spatial.end(), std::size_t(1), std::multiplies<std::size_t>());

        const bool is_3d                       = spatial_dim == 3;
        const auto [piece_d, piece_h, piece_w] = (spatial_dim == 2 || is_3d)
                                                     ? GemmFwdRestPiece(problem)
                                                     : std::array<std::size_t, 3>{1, 1, 1};
        const bool split =
            (spatial_dim == 2 || is_3d) && piece_d * piece_h * piece_w < out_spatial_size;

        return [=](const Handle& handle, const AnyInvokeParams& primitive_params) {
            float time_gemm          = 0;
            const auto& conv_params  = primitive_params.CastTo<miopen::conv::DataInvokeParams>();
            const auto& workSpace    = conv_params.workSpace;
            const auto workSpaceSize = conv_params.workSpaceSize;
            const auto x             = conv_params.tensors.in;
            const auto w             = conv_params.tensors.w;
            const auto y             = conv_params.tensors.out;

            const std::string name = conv.group_count > 1 ? "groupconv" : "convolution";
            MIOPEN_LOG_FUNCTION(name + ", non 1x1");

            if((workSpace == nullptr && workspace_req > 0) || workSpaceSize < workspace_req)
            {
                MIOPEN_THROW("Not enough workspace for GemmFwdRest (" +
                             std::to_string(workSpaceSize) + " provided, " +
                             std::to_string(workspace_req) + " required)");
            }
            if(split)
            {
                // Pieces of output depths [d0, d0 + n_d) x rows [h0, h0 + n_h) x columns
                // [w0, w0 + n_w): Im2Col with the pads shifted by -stride * start (the kernel
                // bounds-checks against the full input), and a GEMM writing those contiguous
                // output columns in place (ldc stays the full output size).
                auto pads               = conv.GetConvPads();
                const auto& strides     = conv.GetConvStrides();
                const std::size_t h_dim = is_3d ? 1 : 0;
                const auto out_d        = is_3d ? out_spatial[0] : std::size_t(1);
                const auto out_h        = out_spatial[h_dim];
                const auto out_w        = out_spatial[h_dim + 1];
                for(std::size_t i = 0; i < in_n; i++)
                {
                    const std::size_t out_offset = i * wei_k * out_spatial_size;
                    const std::size_t in_offset  = i * in_c * in_spatial_size;
                    for(std::size_t d0 = 0; d0 < out_d; d0 += piece_d)
                    {
                        for(std::size_t h0 = 0; h0 < out_h; h0 += piece_h)
                        {
                            for(std::size_t w0 = 0; w0 < out_w; w0 += piece_w)
                            {
                                const auto n_d       = std::min(piece_d, out_d - d0);
                                const auto n_h       = std::min(piece_h, out_h - h0);
                                const auto n_w       = std::min(piece_w, out_w - w0);
                                const auto piece_out = is_3d
                                                           ? std::vector<std::size_t>{n_d, n_h, n_w}
                                                           : std::vector<std::size_t>{n_h, n_w};
                                if(is_3d)
                                    pads[0] =
                                        conv.GetConvPads()[0] - static_cast<int>(strides[0] * d0);
                                pads[h_dim] = conv.GetConvPads()[h_dim] -
                                              static_cast<int>(strides[h_dim] * h0);
                                pads[h_dim + 1] = conv.GetConvPads()[h_dim + 1] -
                                                  static_cast<int>(strides[h_dim + 1] * w0);
                                time_gemm += Im2ColGPU(handle,
                                                       spatial_dim,
                                                       x,
                                                       in_offset,
                                                       in_c,
                                                       in_spatial,
                                                       wei_spatial,
                                                       piece_out,
                                                       pads,
                                                       strides,
                                                       conv.GetConvDilations(),
                                                       workSpace,
                                                       xDesc.GetType(),
                                                       false,
                                                       1);

                                auto gemm_desc            = tmp_gemm_desc;
                                gemm_desc.gfx90a_alt_impl = conv_params.gfx90aFp16alt;
                                gemm_desc.n               = static_cast<int>(n_d * n_h * n_w);
                                gemm_desc.ldb             = gemm_desc.n;
                                const auto gemm_status =
                                    CallGemm(handle,
                                             gemm_desc,
                                             w,
                                             0,
                                             workSpace,
                                             0,
                                             y,
                                             out_offset + (d0 * out_h + h0) * out_w + w0,
                                             GemmBackend_t::rocblas);
                                if(gemm_status != miopenStatusSuccess)
                                    MIOPEN_THROW("GEMM execution failure");
                                if(handle.IsProfilingEnabled())
                                    time_gemm += handle.GetKernelTime();
                            }
                        }
                    }
                }
                if(handle.IsProfilingEnabled())
                {
                    handle.ResetKernelTime();
                    handle.AccumKernelTime(time_gemm);
                }
                return;
            }

            for(std::size_t i = 0; i < in_n; i++)
            {
                std::size_t out_offset = i * wei_k * out_spatial_size;
                std::size_t in_offset  = i * in_c * in_spatial_size;

                time_gemm += Im2ColGPU(handle,
                                       spatial_dim,
                                       x,
                                       in_offset,
                                       in_c,
                                       in_spatial,
                                       wei_spatial,
                                       out_spatial,
                                       conv.GetConvPads(),
                                       conv.GetConvStrides(),
                                       conv.GetConvDilations(),
                                       workSpace,
                                       xDesc.GetType(),
                                       problem.IsLayoutNHWC(),
                                       problem.GetGroupCount());

                std::size_t wksp_offset = 0;
                if(wDesc.GetType() == miopenInt8 && !problem.IsLayoutNHWC())
                {
                    wksp_offset = in_c * wei_spatial_size * out_spatial_size;

                    transpose_packed_MN2NM(handle,
                                           static_cast<int>(in_c * wei_spatial_size),
                                           out_spatial_size,
                                           0,
                                           wksp_offset,
                                           workSpace,
                                           workSpace,
                                           xDesc.GetType());

                    if(handle.IsProfilingEnabled())
                        time_gemm += handle.GetKernelTime();
                }

                miopenStatus_t gemm_status = miopenStatusNotInitialized;

                // tensors.y = tensors.w * Im2Col(tensors.x)
                const auto gemm_desc = [&]() {
                    auto tmp            = tmp_gemm_desc;
                    tmp.gfx90a_alt_impl = conv_params.gfx90aFp16alt;
                    return tmp;
                }();

                if(conv.group_count > 1)
                {
                    gemm_status = CallGemmStridedBatched(handle,
                                                         gemm_desc,
                                                         w,
                                                         0,
                                                         workSpace,
                                                         0,
                                                         y,
                                                         out_offset,
                                                         GemmBackend_t::rocblas);
                }
                else
                {
                    gemm_status = CallGemm(handle,
                                           gemm_desc,
                                           w,
                                           0,
                                           workSpace,
                                           wksp_offset,
                                           y,
                                           out_offset,
                                           GemmBackend_t::rocblas);
                }

                if(gemm_status != miopenStatusSuccess)
                    MIOPEN_THROW("GEMM execution failure");

                if(handle.IsProfilingEnabled())
                    time_gemm += handle.GetKernelTime();
            }

            if(wDesc.GetType() == miopenInt8 && yDesc.GetType() != miopenInt32)
            {
                TensorDescriptor ygemmDesc(miopenInt32, yDesc.GetLengths(), yDesc.GetStrides());

                CastTensor(handle, &conv.lowp_quant, true, ygemmDesc, y, yDesc, y, 0, 0);

                if(handle.IsProfilingEnabled())
                    time_gemm += handle.GetKernelTime();
            }

            if(handle.IsProfilingEnabled())
            {
                handle.ResetKernelTime();
                handle.AccumKernelTime(time_gemm);
            }
        };
    };

    return solution;
#else
    std::ignore = context;
    std::ignore = problem;
    return ConvSolution{miopenStatus_t::miopenStatusUnsupportedOp};
#endif
}

} // namespace conv
} // namespace solver
} // namespace miopen
