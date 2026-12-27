// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <miopen/pooling/solvers.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace miopen::solver::pooling {

struct PoolingNdLaunch
{
    static constexpr std::size_t max_activ_workitem = 65536;

    std::size_t batch;
    std::size_t chal;
    std::size_t dim_d;
    std::size_t dim_h;
    std::size_t dim_w;
    std::uint32_t total_work;
    std::size_t lcl_work;
    std::size_t grp_num;
};

inline bool FitsPoolingNdTensor(const TensorDescriptor& desc,
                                std::size_t max_len,
                                std::size_t max_stride,
                                std::size_t max_offset)
{
    const auto& lens    = desc.GetLengths();
    const auto& strides = desc.GetStrides();
    if(lens.empty() || lens.size() != strides.size())
        return false;

    std::size_t max_index = 0;
    for(std::size_t i = 0; i < lens.size(); ++i)
    {
        const std::size_t len    = lens[i];
        const std::size_t stride = strides[i];
        if(len == 0 || len > max_len || stride > max_stride)
            return false;
        const std::size_t span = len - 1;
        if(span > 0)
        {
            if(stride > (max_offset - max_index) / span)
                return false;
            max_index += span * stride;
        }
    }
    return true;
}

template <OperationType OpType>
std::optional<PoolingNdLaunch>
GetPoolingNdLaunch(const miopen::pooling::ProblemDescription& problem,
                   const PerformanceConfigPoolingNd<OpType>& config)
{
    using miopen::pooling::Direction;
    constexpr bool is_forward = OpType == OperationType::Forward;
    constexpr auto direction  = is_forward ? Direction::Forward : Direction::Backward;
    if(problem.GetDirection() != direction || !config.IsValidValue())
        return std::nullopt;

    constexpr std::size_t max_activ_workitem = PoolingNdLaunch::max_activ_workitem;
    constexpr auto max_u32 = static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    // MIOpenPoolingND.cpp / MIOpenPoolingBwdND.cpp loop `gid += MAX_ACTIV_WORKITEM` in 32-bit
    // unsigned int, so total_work must stay at most UINT32_MAX - MAX_ACTIV_WORKITEM to prevent
    // both signed int overflow and unsigned wraparound.
    constexpr std::size_t max_total_work = max_u32 - max_activ_workitem;
    constexpr auto max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());

    const auto& bot  = problem.GetXDesc();
    const auto& top  = problem.GetYDesc();
    const auto ndims = bot.GetNumDims();
    if constexpr(is_forward)
    {
        if(ndims != 5 || top.GetNumDims() != 5)
            return std::nullopt;
    }
    else
    {
        if((ndims != 4 && ndims != 5) || top.GetNumDims() != ndims)
            return std::nullopt;
    }

    const bool is2d               = (ndims == 4);
    const std::size_t spatial_dim = is2d ? 2 : 3;
    const auto& pd                = problem.GetPooling();
    if(pd.lens.size() != spatial_dim || pd.strides.size() != spatial_dim ||
       pd.pads.size() != spatial_dim)
        return std::nullopt;
    for(std::size_t i = 0; i < spatial_dim; ++i)
    {
        if(pd.strides[i] <= 0)
            return std::nullopt;
    }

    const auto& bot_lens = bot.GetLengths();
    const auto& top_lens = top.GetLengths();
    if constexpr(!is_forward)
    {
        if(problem.GetDXDesc().GetLengths() != bot_lens ||
           problem.GetDYDesc().GetLengths() != top_lens ||
           problem.GetDXDesc().GetType() != bot.GetType() ||
           problem.GetDYDesc().GetType() != top.GetType())
            return std::nullopt;
    }

    // MIOpenPoolingND.cpp computes bot_gbl_off in signed 32-bit int and top_idx in unsigned 32-bit
    // int; MIOpenPoolingBwdND.cpp computes both offsets in unsigned 32-bit int while narrowing
    // spatial coordinates and top_* bounds to signed int.
    constexpr std::size_t bot_max_offset = is_forward ? max_int : max_u32;
    if(!FitsPoolingNdTensor(bot, max_int, bot_max_offset, bot_max_offset) ||
       !FitsPoolingNdTensor(top, max_int, max_u32, max_u32))
        return std::nullopt;

    if(config.pix_w_per_work <= 0 || config.pix_h_per_work <= 0 || config.pix_d_per_work <= 0 ||
       config.local_size <= 0)
        return std::nullopt;
    const std::size_t pix_w    = static_cast<std::size_t>(config.pix_w_per_work);
    const std::size_t pix_h    = static_cast<std::size_t>(config.pix_h_per_work);
    const std::size_t pix_d    = static_cast<std::size_t>(config.pix_d_per_work);
    const std::size_t lcl_work = static_cast<std::size_t>(config.local_size);

    const auto& batch_lens   = is_forward ? bot_lens : top_lens;
    const auto& spatial_lens = is_forward ? top_lens : bot_lens;
    const std::size_t batch  = batch_lens[0];
    const std::size_t chal   = batch_lens[1];
    const std::size_t dim_d  = is2d ? 1 : *(spatial_lens.rbegin() + 2);
    const std::size_t dim_h  = *(spatial_lens.rbegin() + 1);
    const std::size_t dim_w  = *(spatial_lens.rbegin());
    // Guard `(dim + pix - 1) / pix` against signed int overflow in the kernel.
    if(dim_w > max_int - (pix_w - 1) || dim_h > max_int - (pix_h - 1) ||
       dim_d > max_int - (pix_d - 1))
        return std::nullopt;

    const std::size_t pix_blk_w = (dim_w - 1) / pix_w + 1;
    const std::size_t pix_blk_h = (dim_h - 1) / pix_h + 1;
    const std::size_t pix_blk_d = (dim_d - 1) / pix_d + 1;

    std::size_t total_work = batch;
    for(const std::size_t factor : {chal, pix_blk_w, pix_blk_h, pix_blk_d})
    {
        if(factor == 0 || total_work > max_total_work / factor)
            return std::nullopt;
        total_work *= factor;
    }

    const std::size_t activ_work = std::min(total_work, max_activ_workitem);
    const std::size_t grp_num    = (activ_work + lcl_work - 1) / lcl_work;
    if(grp_num == 0 || grp_num > max_u32 / lcl_work)
        return std::nullopt;

    return PoolingNdLaunch{batch,
                           chal,
                           dim_d,
                           dim_h,
                           dim_w,
                           static_cast<std::uint32_t>(total_work),
                           lcl_work,
                           grp_num};
}

template <class Config>
std::optional<Config>
FindPoolingNdConfig([[maybe_unused]] const ExecutionContext& context,
                    [[maybe_unused]] const miopen::pooling::ProblemDescription& problem)
{
#if !MIOPEN_BACKEND_HIP
    return std::nullopt;
#else
    Config seed;
    seed.HeuristicInit(problem);
    if(seed.IsValid(context, problem))
        return seed;

    Config config{false};
    do
    {
        if(!(config == seed) && config.IsValid(context, problem))
            return config;
    } while(config.SetNextValue(problem));
    return std::nullopt;
#endif
}

} // namespace miopen::solver::pooling
