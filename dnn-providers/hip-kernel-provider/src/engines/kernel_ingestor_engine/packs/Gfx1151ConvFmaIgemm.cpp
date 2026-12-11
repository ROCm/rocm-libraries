// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include "engines/kernel_ingestor_engine/packs/Gfx1151ConvFmaIgemm.hpp"

#include <algorithm>
#include <array>
#include <initializer_list>
#include <limits>
#include <string>

#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::gfx1151_conv::fma_igemm
{

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MetadataValues;
using hipdnn_plugin_sdk::ingestor::SavedLaunchInputs;

namespace
{

// Must match kernels/common/conv_fwd_fma_igemm.py.
constexpr int64_t TILE_M = 128;
constexpr int64_t TILE_C = 16;
// Fewer output channels per group leave most of the (at least 32-wide) channel tile idle;
// depthwise convolutions belong to a depthwise kernel.
constexpr int64_t MIN_OUT_CHANNELS_PER_GROUP = 16;
constexpr int64_t MAX_GRID_X_BLOCKS = 0x7fffffff / BLOCK_SIZE;
constexpr int64_t MAX_GRID_Y = 0xffff;
// The channel tiles the kernel is built with, narrowest first.
constexpr std::array<int64_t, 3> TILE_N_CHOICES{32, 64, 128};

constexpr std::string_view DTYPE_FIELD = "dtype";
constexpr std::string_view CHANNELS_LAST_FIELD = "channels_last";
constexpr std::string_view TILE_N_FIELD = "tile_n";

// The builder's parameter names, in launch order.
constexpr std::array<std::string_view, 22> PROBLEM_KERNARG_NAMES{
    "p_N",  "p_C",  "p_Di", "p_Hi", "p_Wi", "p_K",  "p_Z",  "p_Y",  "p_X",  "p_Do", "p_Ho",
    "p_Wo", "p_sD", "p_sH", "p_sW", "p_pD", "p_pH", "p_pW", "p_dD", "p_dH", "p_dW", "p_groups"};

constexpr std::string_view N_VALUE = "n";
constexpr std::string_view C_VALUE = "c";
constexpr std::string_view K_VALUE = "k";
constexpr std::string_view GROUPS_VALUE = "groups";
// Per spatial axis (depth, height, width).
constexpr std::array<std::string_view, 3> IN_VALUES{"in_d", "in_h", "in_w"};
constexpr std::array<std::string_view, 3> FILTER_VALUES{"filter_d", "filter_h", "filter_w"};
constexpr std::array<std::string_view, 3> OUT_VALUES{"out_d", "out_h", "out_w"};
constexpr std::array<std::string_view, 3> PAD_VALUES{"pad_d", "pad_h", "pad_w"};
constexpr std::array<std::string_view, 3> STRIDE_VALUES{"stride_d", "stride_h", "stride_w"};
constexpr std::array<std::string_view, 3> DILATION_VALUES{"dilation_d", "dilation_h", "dilation_w"};
constexpr std::string_view TILE_N_VALUE = "tile_n";

/// The product of @p factors (each at least 1), or @p cap + 1 once it would pass @p cap, so
/// values near INT_MAX (reachable through a saved plan) cannot wrap it.
int64_t cappedProduct(std::initializer_list<int64_t> factors, int64_t cap)
{
    int64_t product = 1;
    for(const int64_t factor : factors)
    {
        if(factor > cap / product)
        {
            return cap + 1;
        }
        product *= factor;
    }
    return product;
}

/// The kernel counts the filter taps and its K iterations (taps x ceil(C per group / TILE_C))
/// in int.
bool kLoopFits(const ConvProblem& problem)
{
    constexpr int64_t INT_LIMIT = std::numeric_limits<int>::max();
    const int64_t channelTiles = (problem.channelsPerGroup() + TILE_C - 1) / TILE_C;
    return cappedProduct({problem.filter[0], problem.filter[1], problem.filter[2], channelTiles},
                         INT_LIMIT)
           <= INT_LIMIT;
}

/// The kernel walks each filter axis up to its dilated extent (filter x dilation) and rounds
/// the channels per group up to TILE_C, both in int.
bool filterWalkFits(const ConvProblem& problem)
{
    constexpr int64_t INT_LIMIT = std::numeric_limits<int>::max();
    for(size_t axis = 0; axis < 3; ++axis)
    {
        if(int64_t{problem.filter[axis]} * problem.dilation[axis] > INT_LIMIT)
        {
            return false;
        }
    }
    return problem.channelsPerGroup() <= INT_LIMIT - (TILE_C - 1);
}

/// The workgroups @p problem launches with the channel tile @p tile, saturating past @p cap.
int64_t workgroups(const ConvProblem& problem, int64_t tile, int64_t cap)
{
    const int64_t channelTiles = (problem.outChannelsPerGroup() + tile - 1) / tile;
    return cappedProduct({gridXBlocks(problem), problem.groups, channelTiles}, cap);
}

} // namespace

int64_t tileN(const ConvProblem& problem, int64_t multiprocessors)
{
    // The time of a launch does not grow with its workgroups while there are no more of them
    // than the device has multiprocessors, so such a launch runs faster over more workgroups
    // of a narrower channel tile.
    const int64_t kPerGroup = problem.outChannelsPerGroup();
    for(const int64_t tile : TILE_N_CHOICES)
    {
        if(kPerGroup <= tile
           || (multiprocessors > 0
               && workgroups(problem, tile, multiprocessors) <= multiprocessors))
        {
            return tile;
        }
    }
    return TILE_N_CHOICES.back();
}

/// ceil(N x Do x Ho x Wo / TILE_M). Saturates past MAX_GRID_X_BLOCKS, so extents near INT_MAX
/// (reachable through a saved plan) cannot wrap the product into the launch limits.
int64_t gridXBlocks(const ConvProblem& problem)
{
    const int64_t m = cappedProduct({problem.n, problem.out[0], problem.out[1], problem.out[2]},
                                    MAX_GRID_X_BLOCKS * TILE_M);
    return (m + TILE_M - 1) / TILE_M;
}

int64_t gridY(const ConvProblem& problem, int64_t tile)
{
    const int64_t kPerGroup = problem.outChannelsPerGroup();
    return problem.groups * ((kPerGroup + tile - 1) / tile);
}

bool serves(const ConvProblem& problem, int64_t multiprocessors)
{
    if(problem.groups > 1 && problem.outChannelsPerGroup() < MIN_OUT_CHANNELS_PER_GROUP)
    {
        return false;
    }
    return gridXBlocks(problem) <= MAX_GRID_X_BLOCKS
           && gridY(problem, tileN(problem, multiprocessors)) <= MAX_GRID_Y && kLoopFits(problem)
           && filterWalkFits(problem);
}

bool isVariantOf(const KernelDefinition& kernel,
                 const ConvProblem& problem,
                 int64_t multiprocessors)
{
    const int64_t channelsLast = problem.layout == Layout::CHANNELS_LAST ? 1 : 0;
    return serves(problem, multiprocessors)
           && kernel.getStringMetadata(std::string(DTYPE_FIELD))
                  == data_objects::EnumNameDataType(problem.dtype)
           && kernel.getIntMetadata(std::string(CHANNELS_LAST_FIELD)) == channelsLast
           && kernel.getIntMetadata(std::string(TILE_N_FIELD)) == tileN(problem, multiprocessors);
}

const std::vector<KernelArgument>&
    kernelSignature(bool hasBias, bool hasActivation, bool hasResidual)
{
    const auto make = [](bool bias, bool activation, bool residual) {
        constexpr auto POINTER_BYTES = static_cast<uint32_t>(sizeof(void*));
        constexpr auto I32_BYTES = static_cast<uint32_t>(sizeof(int32_t));
        constexpr auto F32_BYTES = static_cast<uint32_t>(sizeof(float));
        std::vector<KernelArgument> signature;
        uint32_t offset = 0;
        const auto add = [&](const char* kind, uint32_t bytes, std::string_view name) {
            signature.push_back({kind, bytes, offset, std::string(name)});
            offset += bytes;
        };
        for(const auto* name : {"A", "B", "D"})
        {
            add("global_buffer", POINTER_BYTES, name);
        }
        if(bias)
        {
            add("global_buffer", POINTER_BYTES, "bias");
        }
        if(residual)
        {
            add("global_buffer", POINTER_BYTES, "residual");
        }
        for(const auto name : PROBLEM_KERNARG_NAMES)
        {
            add("by_value", I32_BYTES, name);
        }
        if(activation)
        {
            add("by_value", I32_BYTES, "p_act");
            for(const auto* name : {"p_act_p0", "p_act_p1", "p_act_p2"})
            {
                add("by_value", F32_BYTES, name);
            }
            add("by_value", I32_BYTES, "p_has_bias");
        }
        if(residual)
        {
            add("by_value", I32_BYTES, "p_residual_after_act");
        }
        return signature;
    };
    static const std::vector<KernelArgument> s_plain = make(false, false, false);
    static const std::vector<KernelArgument> s_bias = make(true, false, false);
    static const std::vector<KernelArgument> s_biasActivation = make(true, true, false);
    static const std::vector<KernelArgument> s_biasActivationResidual = make(true, true, true);
    if(hasResidual)
    {
        return s_biasActivationResidual;
    }
    if(hasActivation)
    {
        return s_biasActivation;
    }
    return hasBias ? s_bias : s_plain;
}

void launch(const compilation::IRunnableKernel& kernel,
            hipStream_t stream,
            const void* x,
            const void* w,
            void* y,
            const void* bias,
            bool hasBias,
            const ConvProblem& p,
            const Activation* activation,
            const Residual* residual)
{
    // A 2-D problem carries depth 1, depth stride and dilation 1 and depth padding 0.
    const auto run = [&](auto&&... buffers) {
        const auto withEpilogue = [&](auto&&... epilogue) {
            kernel.launch(stream,
                          buffers...,
                          p.n,
                          p.c,
                          p.in[0],
                          p.in[1],
                          p.in[2],
                          p.k,
                          p.filter[0],
                          p.filter[1],
                          p.filter[2],
                          p.out[0],
                          p.out[1],
                          p.out[2],
                          p.stride[0],
                          p.stride[1],
                          p.stride[2],
                          p.pad[0],
                          p.pad[1],
                          p.pad[2],
                          p.dilation[0],
                          p.dilation[1],
                          p.dilation[2],
                          p.groups,
                          epilogue...);
        };
        if(residual != nullptr)
        {
            withEpilogue(static_cast<int>(activation->mode),
                         activation->p0,
                         activation->p1,
                         activation->p2,
                         hasBias ? 1 : 0,
                         residual->afterActivation ? 1 : 0);
        }
        else if(activation != nullptr)
        {
            withEpilogue(static_cast<int>(activation->mode),
                         activation->p0,
                         activation->p1,
                         activation->p2,
                         hasBias ? 1 : 0);
        }
        else
        {
            withEpilogue();
        }
    };
    if(residual != nullptr)
    {
        run(x, w, y, bias, residual->data);
    }
    else if(hasBias || activation != nullptr)
    {
        run(x, w, y, bias);
    }
    else
    {
        run(x, w, y);
    }
}

void addProblemLaunchValues(MetadataValues& values, const ConvProblem& problem, int64_t tile)
{
    values[std::string(N_VALUE)] = int64_t{problem.n};
    values[std::string(C_VALUE)] = int64_t{problem.c};
    values[std::string(K_VALUE)] = int64_t{problem.k};
    values[std::string(GROUPS_VALUE)] = int64_t{problem.groups};
    for(size_t axis = 0; axis < 3; ++axis)
    {
        values[std::string(IN_VALUES[axis])] = int64_t{problem.in[axis]};
        values[std::string(FILTER_VALUES[axis])] = int64_t{problem.filter[axis]};
        values[std::string(OUT_VALUES[axis])] = int64_t{problem.out[axis]};
        values[std::string(PAD_VALUES[axis])] = int64_t{problem.pad[axis]};
        values[std::string(STRIDE_VALUES[axis])] = int64_t{problem.stride[axis]};
        values[std::string(DILATION_VALUES[axis])] = int64_t{problem.dilation[axis]};
    }
    values[std::string(TILE_N_VALUE)] = tile;
}

std::vector<std::string_view> problemLaunchValueNames()
{
    std::vector<std::string_view> names{N_VALUE, C_VALUE, K_VALUE, GROUPS_VALUE};
    for(const auto* axisNames :
        {&IN_VALUES, &FILTER_VALUES, &OUT_VALUES, &PAD_VALUES, &STRIDE_VALUES, &DILATION_VALUES})
    {
        names.insert(names.end(), axisNames->begin(), axisNames->end());
    }
    names.push_back(TILE_N_VALUE);
    return names;
}

ProblemLaunchInputs readProblemLaunchValues(const SavedLaunchInputs& inputs)
{
    constexpr int64_t INT_MAX_VALUE = std::numeric_limits<int>::max();
    const auto positive = [&inputs](std::string_view name) {
        return static_cast<int>(requireLaunchInt(inputs, name, 1, INT_MAX_VALUE));
    };

    ProblemLaunchInputs launch;
    auto& problem = launch.problem;
    problem.n = positive(N_VALUE);
    problem.c = positive(C_VALUE);
    problem.k = positive(K_VALUE);
    problem.groups = positive(GROUPS_VALUE);
    for(size_t axis = 0; axis < 3; ++axis)
    {
        problem.in[axis] = positive(IN_VALUES[axis]);
        problem.filter[axis] = positive(FILTER_VALUES[axis]);
        problem.out[axis] = positive(OUT_VALUES[axis]);
        problem.pad[axis]
            = static_cast<int>(requireLaunchInt(inputs, PAD_VALUES[axis], 0, INT_MAX_VALUE));
        problem.stride[axis] = positive(STRIDE_VALUES[axis]);
        problem.dilation[axis] = positive(DILATION_VALUES[axis]);
    }
    problem.spatialRank = problem.in[0] == 1 && problem.filter[0] == 1 ? 2 : 3;
    launch.tileN = requireLaunchInt(inputs, TILE_N_VALUE, 1, INT_MAX_VALUE);

    // The grid is sized for the saved tile, the one the saved kernel was built for. No kernel
    // is built for another width.
    if(std::find(TILE_N_CHOICES.begin(), TILE_N_CHOICES.end(), launch.tileN)
       == TILE_N_CHOICES.end())
    {
        serialization::refuseIngestorPlan(
            serialization::IngestorPlanRefusal::INCOMPATIBLE,
            "launch values of dispatch '" + inputs.dispatchSymbol + "' save channel tile "
                + std::to_string(launch.tileN) + ", which no kernel is built for");
    }
    if(problem.c % problem.groups != 0 || problem.k % problem.groups != 0
       || gridXBlocks(problem) > MAX_GRID_X_BLOCKS || gridY(problem, launch.tileN) > MAX_GRID_Y
       || !kLoopFits(problem) || !filterWalkFits(problem))
    {
        serialization::refuseIngestorPlan(
            serialization::IngestorPlanRefusal::INCOMPATIBLE,
            "launch values of dispatch '" + inputs.dispatchSymbol
                + "' give groups that do not divide 'c' and 'k', a grid beyond the launch limits, "
                  "or a K loop or filter walk beyond int");
    }
    return launch;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::gfx1151_conv::fma_igemm

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
