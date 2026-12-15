// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <miopen/pooling/solvers.hpp>

#include <miopen/pooling/invoke_params.hpp>
#include <miopen/datatype.hpp>
#include <miopen/pooling.hpp>
#include <miopen/kernel_build_params.hpp>
#include <miopen/mlo_internal.hpp>
#include <miopen/solver/implicitgemm_util.hpp>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>

#define WORKAROUND_ISSUE_MIFIN_80 1 // https://github.com/ROCm/MIFin/issues/80

namespace miopen {

namespace solver {

namespace pooling {

namespace {

struct BackwardNdLaunch
{
    std::size_t batch;
    std::size_t chal;
    std::size_t bot_d;
    std::size_t bot_h;
    std::size_t bot_w;
    std::uint32_t total_work;
    std::size_t lcl_work;
    std::size_t grp_num;
};

std::optional<BackwardNdLaunch>
GetBackwardNdLaunch(const ExecutionContext& context,
                    const miopen::pooling::ProblemDescription& problem,
                    const PerformanceConfigPoolingNdBackward& config)
{
    constexpr std::size_t max_activ_workitem = 65536;
    // MIOpenPoolingBwdND.cpp loops `gid += MAX_ACTIV_WORKITEM` in 32-bit unsigned int.
    constexpr std::size_t max_total_work =
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) - max_activ_workitem;
    constexpr auto max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());

    const auto& bot  = problem.GetXDesc();
    const auto& top  = problem.GetYDesc();
    const auto ndims = bot.GetNumDims();
    if((ndims != 4 && ndims != 5) || top.GetNumDims() != ndims)
        return std::nullopt;
    const bool is2d               = (ndims == 4);
    const std::size_t spatial_dim = is2d ? 2 : 3;
    const auto& pd                = problem.GetPooling();
    if(pd.lens.size() != spatial_dim || pd.strides.size() != spatial_dim ||
       pd.pads.size() != spatial_dim)
        return std::nullopt;

    if(config.pix_w_per_work <= 0 || config.pix_h_per_work <= 0 || config.pix_d_per_work <= 0)
        return std::nullopt;
#if WORKAROUND_ISSUE_MIFIN_80
    if(config.local_size <= 0)
        return std::nullopt;
    const std::size_t lcl_work = static_cast<std::size_t>(config.local_size);
#else
    const std::size_t lcl_work = context.GetStream().GetWavefrontWidth();
    if(lcl_work == 0)
        return std::nullopt;
#endif
    (void)context;

    const auto& bot_lens    = bot.GetLengths();
    const auto& top_lens    = top.GetLengths();
    const std::size_t batch = top_lens[0];
    const std::size_t chal  = top_lens[1];
    const std::size_t bot_d = is2d ? 1 : *(bot_lens.rbegin() + 2);
    const std::size_t bot_h = *(bot_lens.rbegin() + 1);
    const std::size_t bot_w = *(bot_lens.rbegin());
    if(batch == 0 || chal == 0 || bot_d == 0 || bot_h == 0 || bot_w == 0 || batch > max_int ||
       chal > max_int || bot_d > max_int || bot_h > max_int || bot_w > max_int)
        return std::nullopt;

    const std::size_t pix_blk_w = (bot_w - 1) / static_cast<std::size_t>(config.pix_w_per_work) + 1;
    const std::size_t pix_blk_h = (bot_h - 1) / static_cast<std::size_t>(config.pix_h_per_work) + 1;
    const std::size_t pix_blk_d = (bot_d - 1) / static_cast<std::size_t>(config.pix_d_per_work) + 1;

    std::size_t total_work = batch;
    for(const std::size_t factor : {chal, pix_blk_w, pix_blk_h, pix_blk_d})
    {
        if(factor == 0 || total_work > max_total_work / factor)
            return std::nullopt;
        total_work *= factor;
    }

    const std::size_t activ_work = std::min(total_work, max_activ_workitem);
    const std::size_t grp_num    = (activ_work + lcl_work - 1) / lcl_work;
    constexpr auto max_u32 = static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    if(grp_num == 0 || grp_num > max_u32 / lcl_work)
        return std::nullopt;

    return BackwardNdLaunch{batch,
                            chal,
                            bot_d,
                            bot_h,
                            bot_w,
                            static_cast<std::uint32_t>(total_work),
                            lcl_work,
                            grp_num};
}

std::optional<PerformanceConfigPoolingNdBackward>
FindBackwardNdConfig(const ExecutionContext& context,
                     const miopen::pooling::ProblemDescription& problem)
{
    PerformanceConfigPoolingNdBackward seed;
    seed.HeuristicInit(problem);
    if(GetBackwardNdLaunch(context, problem, seed).has_value())
        return seed;

    PerformanceConfigPoolingNdBackward config{false};
    do
    {
        if(config.IsValidValue() && GetBackwardNdLaunch(context, problem, config).has_value())
            return config;
    } while(config.SetNextValue(problem));
    return std::nullopt;
}

} // namespace

bool PoolingBackwardNd::IsApplicable(const ExecutionContext& context,
                                     const miopen::pooling::ProblemDescription& problem) const
{
    static const auto strict = TensorDescriptor::LayoutValidationMode::StrictDecreasingStrides;

    return problem.GetDirection() == miopen::pooling::Direction::Backward          //
           && problem.GetXDesc().GetType() == problem.GetYDesc().GetType()         //
           && (problem.GetXDesc().GetType() == miopenFloat                         //
               || problem.GetXDesc().GetType() == miopenHalf                       //
               || problem.GetXDesc().GetType() == miopenBFloat16)                  //
           && (problem.GetPooling().GetMode() == miopenPoolingMax                  //
               || problem.GetPooling().GetMode() == miopenPoolingAverage           //
               || problem.GetPooling().GetMode() == miopenPoolingAverageInclusive) //
           && (                                                                    //
                  (problem.GetXDesc().GetNumDims() == 5                            //
                   && problem.GetXDesc().IsPossibleLayout4D5D("NCDHW", strict)     //
                   && problem.GetYDesc().IsPossibleLayout4D5D("NCDHW", strict))    //
                  ||                                                               //
                  (problem.GetXDesc().GetNumDims() == 4                            //
                   && problem.GetXDesc().IsPossibleLayout4D5D("NCHW", strict)      //
                   && problem.GetYDesc().IsPossibleLayout4D5D("NCHW", strict))     //
                  )                                                                //
           /// \todo This solver does not support workspace index mask mode yet.
           &&
           !(problem.GetPooling().GetMode() == miopenPoolingMax //
             && problem.GetPooling().GetWorkspaceIndexMode() == miopenPoolingWorkspaceIndexMask) &&
           FindBackwardNdConfig(context, problem).has_value();
}

ConvSolution PoolingBackwardNd::GetSolution(const ExecutionContext& context,
                                            const miopen::pooling::ProblemDescription& problem,
                                            const PerformanceConfigPoolingNdBackward& config) const
{
    const auto launch = GetBackwardNdLaunch(context, problem, config);
    if(!launch)
        return ConvSolution{miopenStatusNotImplemented};

    auto result        = ConvSolution{miopenStatusSuccess};
    auto kernel        = KernelInfo{};
    kernel.kernel_file = "MIOpenPoolingBwdND.cpp";
    kernel.kernel_name = "mloPoolingND";

    if(problem.GetPooling().GetMode() == miopenPoolingMax)
    {
        kernel.kernel_name += "MaxBwd";
    }
    else if(problem.GetPooling().GetMode() == miopenPoolingAverage ||
            problem.GetPooling().GetMode() == miopenPoolingAverageInclusive)
    {
        kernel.kernel_name += "AveBwd";
    }

    const auto& bot = problem.GetXDesc();
    const auto& top = problem.GetYDesc();

    std::size_t batch_sz, n_inputs, in_height, in_width;
    std::tie(batch_sz, n_inputs, in_height, in_width) = miopen::tien<4>(bot.GetLengths(), 1);

    const int pooling_method = (problem.GetPooling().GetMode() == miopenPoolingMax)
                                   ? MLO_POOLING_OP_MAX
                                   : ((problem.GetPooling().GetMode() == miopenPoolingAverage)
                                          ? MLO_POOLING_OP_AVE
                                          : MLO_POOLING_OP_AVE_INCLUSIVE);

    const int pix_w_per_work = config.pix_w_per_work;
    const int pix_h_per_work = config.pix_h_per_work;
    const int pix_d_per_work = config.pix_d_per_work;

    const auto batch = launch->batch;
    const auto chal  = launch->chal;

    const bool is2d = (bot.GetNumDims() == 4);

    const auto bot_d = launch->bot_d;
    const auto bot_h = launch->bot_h;
    const auto bot_w = launch->bot_w;

    constexpr int max_activ_workitem = 65536;
    const auto total_work            = launch->total_work;
    const auto lcl_work              = launch->lcl_work;
    const auto grp_num               = launch->grp_num;
    auto strides                     = problem.GetPooling().strides;
    auto lens                        = problem.GetPooling().lens;
    auto pads                        = problem.GetPooling().pads;

    if(is2d)
    {
        strides.push_back(strides[1]);
        strides[1] = strides[0];
        lens.push_back(lens[1]);
        lens[1] = lens[0];
        lens[0] = 1;
        pads.push_back(pads[1]);
        pads[1] = pads[0];
        pads[0] = 0;
    }

    bool territory_overlap = false;
    for(std::size_t i = 0; i < strides.size(); i++)
        territory_overlap |= (strides[i] < lens[i]);

    const auto build_params =
        KernelBuildParameters{
            {"MLO_POOLING_OP_ID", pooling_method},
            {"MAX_ACTIV_WORKITEM", max_activ_workitem},
            {"MLO_POOLING_GROUP_SZ0", lcl_work},
            {"MLO_POOLING_GROUP_SZ1", 1},
            {"MLO_POOLING_GROUP_SZ2", 1},
            {"PIX_W_PER_WORK", pix_w_per_work},
            {"PIX_H_PER_WORK", pix_h_per_work},
            {"PIX_D_PER_WORK", pix_d_per_work},
            {"KERNEL_SZ_D", lens[0]},
            {"KERNEL_SZ_H", lens[1]},
            {"KERNEL_SZ_W", lens[2]},
            {"STRIDE_D", strides[0]},
            {"STRIDE_H", strides[1]},
            {"STRIDE_W", strides[2]},
            {"TERRITORY_OVERLAP", static_cast<int>(territory_overlap)},
            {"MLO_POOLING_INDEX_TYPE",
             get_pooling_index_type_name(problem.GetPooling().GetIndexType())},
        }
        << GetDataTypeKBP(problem.GetDYDesc().GetType(), context.GetStream().GetDeviceName());

    kernel.comp_options = build_params.GenerateFor(kbp::HIP{});

    kernel.l_wk = {lcl_work, 1, 1};
    kernel.g_wk = {lcl_work * grp_num, 1, 1};

    result.construction_params.push_back(kernel);

    const auto top_d = is2d ? 1 : *(top.GetLengths().rbegin() + 2);
    const auto top_h = *(top.GetLengths().rbegin() + 1);
    const auto top_w = *(top.GetLengths().rbegin());

    auto unpackStrides = [is2d](const auto& strides_) {
        return std::make_tuple(strides_[0], // N stride
                               strides_[1], // C stride
                               strides_[2], // D stride. Same as H_stride in 3D converted from 2D.
                               is2d         //
                                   ? strides_[2] // 2D H stride
                                   : strides_[3] // 3D H stride
        );
    };

    std::size_t bot_n_stride, bot_c_stride, bot_d_stride, bot_h_stride;
    std::size_t top_n_stride, top_c_stride, top_d_stride, top_h_stride;
    std::tie(bot_n_stride, bot_c_stride, bot_d_stride, bot_h_stride) =
        unpackStrides(bot.GetStrides());
    std::tie(top_n_stride, top_c_stride, top_d_stride, top_h_stride) =
        unpackStrides(top.GetStrides());

    result.invoker_factory = [=](const std::vector<Kernel>& kernels) {
        return [=](const Handle& handle_, const AnyInvokeParams& raw_params) {
            decltype(auto) kernel_ = handle_.Run(kernels.front());
            decltype(auto) params  = raw_params.CastTo<miopen::pooling::BwdInvokeParams>();

            if(params.pooling.GetMode() == miopenPoolingMax)
            {
                kernel_(params.dy,
                        params.dx,
                        params.workspace,
                        static_cast<unsigned>(pads[0]),
                        static_cast<unsigned>(pads[1]),
                        static_cast<unsigned>(pads[2]),
                        static_cast<unsigned>(batch),
                        static_cast<unsigned>(chal),
                        static_cast<unsigned>(bot_d),
                        static_cast<unsigned>(bot_h),
                        static_cast<unsigned>(bot_w),
                        static_cast<unsigned>(top_d),
                        static_cast<unsigned>(top_h),
                        static_cast<unsigned>(top_w),
                        static_cast<unsigned>(bot_n_stride),
                        static_cast<unsigned>(bot_c_stride),
                        static_cast<unsigned>(bot_d_stride),
                        static_cast<unsigned>(bot_h_stride),
                        static_cast<unsigned>(top_n_stride),
                        static_cast<unsigned>(top_c_stride),
                        static_cast<unsigned>(top_d_stride),
                        static_cast<unsigned>(top_h_stride),
                        static_cast<unsigned>(total_work));
            }
            else
            {
                kernel_(params.dy,
                        params.dx,
                        static_cast<unsigned>(pads[0]),
                        static_cast<unsigned>(pads[1]),
                        static_cast<unsigned>(pads[2]),
                        static_cast<unsigned>(batch),
                        static_cast<unsigned>(chal),
                        static_cast<unsigned>(bot_d),
                        static_cast<unsigned>(bot_h),
                        static_cast<unsigned>(bot_w),
                        static_cast<unsigned>(top_d),
                        static_cast<unsigned>(top_h),
                        static_cast<unsigned>(top_w),
                        static_cast<unsigned>(bot_n_stride),
                        static_cast<unsigned>(bot_c_stride),
                        static_cast<unsigned>(bot_d_stride),
                        static_cast<unsigned>(bot_h_stride),
                        static_cast<unsigned>(top_n_stride),
                        static_cast<unsigned>(top_c_stride),
                        static_cast<unsigned>(top_d_stride),
                        static_cast<unsigned>(top_h_stride),
                        static_cast<unsigned>(total_work));
            }
        };
    };

    return result;
}

std::size_t
PoolingBackwardNd::GetWorkspaceSize(const ExecutionContext&,
                                    const miopen::pooling::ProblemDescription& problem) const
{
    if(problem.GetPooling().GetMode() != miopenPoolingMax)
        return 0;
    return problem.GetYDesc().GetElementSize() * get_data_size(problem.GetPooling().GetIndexType());
}

bool PerformanceConfigPoolingNdBackward::SetNextValue(const miopen::pooling::ProblemDescription&)
{
#if !MIOPEN_BACKEND_HIP
    return false;
#else
#if WORKAROUND_ISSUE_MIFIN_80
    constexpr std::size_t wavesize = 64;
    if(!NextTwoPower<min_pix_per_work, max_pix_per_work>(pix_w_per_work))
        return true;
    if(!NextTwoPower<min_pix_per_work, max_pix_per_work>(pix_h_per_work))
        return true;
    if(!NextTwoPower<min_pix_per_work, max_pix_per_work>(pix_d_per_work))
        return true;
    if(!NextTwoPower<1, wavesize>(local_size))
        return true;
    return false;
#else
    return false;
#endif
#endif
}

bool PerformanceConfigPoolingNdBackward::IsValidValue() const
{
#if WORKAROUND_ISSUE_MIFIN_80
    constexpr std::size_t wavesize = 64;
    if(!IsTwoPower<min_pix_per_work, max_pix_per_work>(pix_w_per_work))
        return false;
    if(!IsTwoPower<min_pix_per_work, max_pix_per_work>(pix_h_per_work))
        return false;
    if(!IsTwoPower<min_pix_per_work, max_pix_per_work>(pix_d_per_work))
        return false;
    if(!IsTwoPower<1, wavesize>(local_size))
        return false;
    return true;
#else
    return false;
#endif
}

bool PoolingBackwardNd::IsValidPerformanceConfig(
    const ExecutionContext& context,
    const miopen::pooling::ProblemDescription& problem,
    const PerformanceConfigPoolingNdBackward& config) const
{
    return config.IsValid(context, problem) &&
           GetBackwardNdLaunch(context, problem, config).has_value();
}

PerformanceConfigPoolingNdBackward PoolingBackwardNd::GetDefaultPerformanceConfig(
    const ExecutionContext& context, const miopen::pooling::ProblemDescription& problem) const
{
    if(const auto config = FindBackwardNdConfig(context, problem))
        return *config;
    MIOPEN_THROW(miopenStatusNotImplemented, "No legal PoolingBackwardNd launch configuration");
}
PerformanceConfigPoolingNdBackward
PoolingBackwardNd::Search(const ExecutionContext& context,
                          const miopen::pooling::ProblemDescription& problem,
                          const AnyInvokeParams& invoke_context) const
{
    return GenericSearch(*this, context, problem, invoke_context);
}

} // namespace pooling

} // namespace solver

} // namespace miopen
