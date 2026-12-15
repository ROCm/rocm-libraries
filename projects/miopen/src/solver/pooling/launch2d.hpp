// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <miopen/hipoc_kernel.hpp>
#include <miopen/pooling/solvers.hpp>

#include <algorithm>
#include <array>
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

template <OperationType OpType>
std::optional<Pooling2dLaunch>
GetPooling2dLaunch(const ExecutionContext& context,
                   const miopen::pooling::ProblemDescription& problem,
                   const PerformanceConfigPooling2d<OpType>& config)
{
    if(!IsPooling2dProblem<OpType>(problem) || !config.IsValidValue(problem))
        return std::nullopt;

    std::size_t gx = config.local_size0;
    std::size_t gy = config.local_size1;
    // Forward historically ignores the serialized horizontal pixel tile and adjusts the
    // local sizes; validate those effective dimensions, not the serialized local sizes.
    constexpr bool forward = OpType == OperationType::Forward;
    const auto pix_x       = forward ? 1 : config.out_pix_tile0;
    const auto pix_y       = config.out_pix_tile1;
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
    // Tile counts are passed as int kernel arguments.
    constexpr std::size_t max_tiles = std::numeric_limits<int>::max();
    if(tiles_x == 0 || tiles_y == 0 || tiles_x > max_tiles || tiles_y > max_tiles)
        return std::nullopt;

    std::size_t nc = lengths[0];
    if(nc == 0 || !MultiplyPooling2dGrid(nc, lengths[1]))
        return std::nullopt;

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
