// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <miopen/hipoc_kernel.hpp>
#include <miopen/pooling/solvers.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace miopen::solver::pooling {

template <OperationType OpType>
bool IsPooling2dProblem(const miopen::pooling::ProblemDescription& problem)
{
    using miopen::pooling::Direction;
    constexpr auto direction =
        OpType == OperationType::Forward ? Direction::Forward : Direction::Backward;
    const auto& pd = problem.GetPooling();
    const auto& x  = problem.GetXDesc().GetLengths();
    const auto& y  = problem.GetYDesc().GetLengths();
    if(problem.GetDirection() != direction || x.size() != 4 || y.size() != 4 ||
       pd.lens.size() != 2 || pd.strides.size() != 2 || pd.pads.size() != 2 || pd.strides[0] <= 0 ||
       pd.strides[1] <= 0)
        return false;

    if constexpr(OpType == OperationType::Backward)
    {
        // The grid is built for X/Y, but the kernel receives DX/DY.
        return problem.GetDXDesc().GetLengths() == x && problem.GetDYDesc().GetLengths() == y;
    }
    return true;
}

struct Pooling2dLaunch
{
    std::array<std::size_t, 3> local;
    std::array<std::size_t, 3> global;
    int pix_x;
    int pix_y;
    int tiles_x;
    int tiles_y;
    bool linear_grid;
};

// HIP's global work-item dimensions must be strictly less than 2^32. Check each factor
// before multiplying, including intermediate products of the folded grid.
inline bool MultiplyPooling2dGrid(std::size_t& product, std::size_t factor)
{
    constexpr auto max_work_items = std::numeric_limits<std::uint32_t>::max();
    if(factor == 0 || product > max_work_items / factor)
        return false;
    product *= factor;
    return true;
}

inline bool FitsPooling2dTensor(const TensorDescriptor& desc,
                                std::size_t max_batch,
                                std::size_t max_len,
                                std::size_t max_stride,
                                std::size_t max_offset)
{
    const auto& lens    = desc.GetLengths();
    const auto& strides = desc.GetStrides();
    if(lens.size() != 4 || strides.size() != 4)
        return false;

    std::size_t max_index = 0;
    for(std::size_t i = 0; i < 4; ++i)
    {
        const std::size_t len    = lens[i];
        const std::size_t stride = strides[i];
        const std::size_t limit  = (i == 0) ? max_batch : max_len;
        if(len == 0 || len > limit || stride > max_stride)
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
std::optional<Pooling2dLaunch>
GetPooling2dLaunch(const ExecutionContext& context,
                   const miopen::pooling::ProblemDescription& problem,
                   const PerformanceConfigPooling2d<OpType>& config)
{
    if(!IsPooling2dProblem<OpType>(problem) || !config.IsValidValue(problem))
        return std::nullopt;

    constexpr auto max_int = static_cast<std::size_t>(std::numeric_limits<int>::max());
    constexpr auto max_u32 = static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max());
    constexpr bool forward = OpType == OperationType::Forward;
    // Forward passes C/H/W and strides as signed int and computes unsigned 32-bit element offsets
    // (MIOpenPooling.cpp). Backward computes all coordinates, ob, and element offsets in signed
    // 32-bit int using DX/DY descriptors (MIOpenPoolingBwd.cpp).
    if constexpr(forward)
    {
        if(!FitsPooling2dTensor(problem.GetXDesc(), max_u32, max_int, max_int, max_u32) ||
           !FitsPooling2dTensor(problem.GetYDesc(), max_u32, max_int, max_int, max_u32))
            return std::nullopt;
    }
    else
    {
        if(!FitsPooling2dTensor(problem.GetDXDesc(), max_int, max_int, max_int, max_int) ||
           !FitsPooling2dTensor(problem.GetDYDesc(), max_int, max_int, max_int, max_int))
            return std::nullopt;
    }

    std::size_t gx = config.local_size0;
    std::size_t gy = config.local_size1;
    // Forward historically ignores the serialized horizontal pixel tile and adjusts the
    // local sizes; validate those effective dimensions, not the serialized local sizes.
    const auto pix_x = forward ? 1 : config.out_pix_tile0;
    const auto pix_y = config.out_pix_tile1;
    if constexpr(forward)
    {
        gy /= pix_y;
        while(gx * gy > 256 && gx > 1)
            gx >>= 1;
    }

    const auto& lengths =
        forward ? problem.GetYDesc().GetLengths() : problem.GetXDesc().GetLengths();
    const auto tile_w  = gx * pix_x;
    const auto tile_h  = gy * pix_y;
    const auto tiles_x = lengths[3] / tile_w + (lengths[3] % tile_w != 0);
    const auto tiles_y = lengths[2] / tile_h + (lengths[2] % tile_h != 0);
    // Tile counts are passed as int kernel arguments; backward also computes tile coordinates
    // (wg.x_tile * tile_w + lcl_id0 * pix_x + l) in signed int.
    const std::size_t max_tiles_x = forward ? max_int : max_int / tile_w;
    const std::size_t max_tiles_y = forward ? max_int : max_int / tile_h;
    if(tiles_x == 0 || tiles_y == 0 || tiles_x > max_tiles_x || tiles_y > max_tiles_y)
        return std::nullopt;

    std::size_t nc = lengths[0];
    if(nc == 0 || !MultiplyPooling2dGrid(nc, lengths[1]))
        return std::nullopt;
    if constexpr(!forward)
    {
        // Backward stores wg.ob (0 .. N*C - 1) in signed int.
        if(nc > max_int + 1)
            return std::nullopt;
    }

    // Preserve the architecture's workgroup limit (not a work-item limit) on Y/Z.
    const bool linear_grid =
        std::max(tiles_y, nc) > GetMaxWorkgroupsYZ(context.GetStream().GetDeviceName());
    auto global_x = gx;
    auto global_y = gy;
    if(!MultiplyPooling2dGrid(global_x, tiles_x))
        return std::nullopt;
    if(linear_grid)
    {
        if(!MultiplyPooling2dGrid(global_x, tiles_y) || !MultiplyPooling2dGrid(global_x, nc))
            return std::nullopt;
    }
    else if(!MultiplyPooling2dGrid(global_y, tiles_y))
    {
        return std::nullopt;
    }

    return Pooling2dLaunch{{gx, gy, 1},
                           {global_x, global_y, linear_grid ? 1 : nc},
                           pix_x,
                           pix_y,
                           static_cast<int>(tiles_x),
                           static_cast<int>(tiles_y),
                           linear_grid};
}

template <class Config>
std::optional<Config> FindPooling2dConfig(const ExecutionContext& context,
                                          const miopen::pooling::ProblemDescription& problem)
{
    Config seed;
    seed.HeuristicInit(problem);
    if(seed.IsValid(context, problem))
        return seed;

    // Walk the same space as tuning, in its existing order, only if the seed does not fit.
    Config config{false};
    do
    {
        if(!(config == seed) && config.IsValid(context, problem))
            return config;
    } while(config.SetNextValue(problem));
    return std::nullopt;
}

} // namespace miopen::solver::pooling
