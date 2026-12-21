// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include "engines/kernel_ingestor_engine/packs/ConvRdnaDgradFma.hpp"

#include <array>
#include <cstddef>
#include <limits>
#include <string>

#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv_rdna::dgrad_fma
{

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MetadataValues;
using hipdnn_plugin_sdk::ingestor::SavedLaunchInputs;

namespace
{

// Must match kernels/ConvDgradFmaIgemm.cpp.
constexpr int64_t TILE_M = 128;
constexpr int64_t TILE_C = 16;
// One dx channel per group is the depthwise shape, which belongs to a depthwise kernel family.
constexpr int64_t MIN_DX_CHANNELS_PER_GROUP = 2;
constexpr int64_t MAX_GRID_X_BLOCKS = 0x7fffffff / BLOCK_SIZE;
constexpr int64_t MAX_GRID_Y = 0xffff;
/// The height axis of ConvProblem's right-aligned spatial slots.
constexpr size_t H = 1;

constexpr std::string_view FAMILY_FIELD = "kernel_family";
constexpr std::string_view DTYPE_FIELD = "dtype";
constexpr std::string_view LAYOUT_FIELD = "layout";
constexpr std::string_view TILE_N_FIELD = "tile_n";

constexpr std::string_view N_VALUE = "n";
constexpr std::string_view C_VALUE = "c";
constexpr std::string_view K_VALUE = "k";
constexpr std::string_view GROUPS_VALUE = "groups";
// Per spatial slot (depth, height, width); a 2-D launch saves height and width only.
constexpr std::array<std::string_view, 3> IN_VALUES{"in_d", "in_h", "in_w"};
constexpr std::array<std::string_view, 3> FILTER_VALUES{"filter_d", "filter_h", "filter_w"};
constexpr std::array<std::string_view, 3> OUT_VALUES{"out_d", "out_h", "out_w"};
constexpr std::array<std::string_view, 3> PAD_VALUES{"pad_d", "pad_h", "pad_w"};
constexpr std::array<std::string_view, 3> STRIDE_VALUES{"stride_d", "stride_h", "stride_w"};
constexpr std::array<std::string_view, 3> DILATION_VALUES{"dilation_d", "dilation_h", "dilation_w"};

int64_t ceilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

/// The first spatial slot a problem of @p spatialRank uses.
size_t firstSlot(int spatialRank)
{
    return static_cast<size_t>(3 - spatialRank);
}

/// The kernel's CONV_DTYPE for a dtype.
int dtypeCode(data_objects::DataType dtype)
{
    if(dtype == data_objects::DataType::FLOAT)
    {
        return 0;
    }
    return dtype == data_objects::DataType::HALF ? 1 : 2;
}

/// The kernel counts the taps and its K iterations (taps x ceil(dy channels per group /
/// TILE_C)) in int.
bool kLoopFits(const ConvProblem& problem)
{
    int64_t iterations = ceilDiv(problem.outChannelsPerGroup(), TILE_C);
    for(const int extent : problem.filter)
    {
        iterations *= extent;
        if(iterations > std::numeric_limits<int>::max())
        {
            return false;
        }
    }
    return true;
}

bool launchFits(const ConvProblem& problem)
{
    return gridXBlocks(problem) <= MAX_GRID_X_BLOCKS && gridY(problem) <= MAX_GRID_Y
           && kLoopFits(problem);
}

} // namespace

int64_t tileN(const ConvProblem& problem)
{
    const int64_t cPerGroup = problem.channelsPerGroup();
    if(cPerGroup <= 32)
    {
        return 32;
    }
    return cPerGroup <= 64 ? 64 : 128;
}

/// sd x sh x sw runs, each ceil(N x ceil(Di / sd) x ceil(Hi / sh) x ceil(Wi / sw) / TILE_M)
/// blocks long; a 2-D problem has depth 1 and depth stride 1. Saturates at
/// MAX_GRID_X_BLOCKS + 1.
int64_t gridXBlocks(const ConvProblem& problem)
{
    constexpr int64_t TOO_MANY = MAX_GRID_X_BLOCKS + 1;
    int64_t phases = 1;
    int64_t phasePositions = problem.n;
    for(size_t axis = 0; axis < 3; ++axis)
    {
        phases *= problem.stride[axis];
        phasePositions *= ceilDiv(problem.in[axis], problem.stride[axis]);
        if(phases > MAX_GRID_X_BLOCKS || phasePositions > MAX_GRID_X_BLOCKS * TILE_M)
        {
            return TOO_MANY;
        }
    }
    const int64_t blocks = ceilDiv(phasePositions, TILE_M);
    return blocks > MAX_GRID_X_BLOCKS / phases ? TOO_MANY : phases * blocks;
}

int64_t gridY(const ConvProblem& problem)
{
    return problem.groups * ceilDiv(problem.channelsPerGroup(), tileN(problem));
}

bool isOneD(const ConvProblem& problem)
{
    return problem.spatialRank == 2 && problem.in[H] == 1 && problem.out[H] == 1
           && problem.filter[H] == 1 && problem.pad[H] == 0;
}

bool serves(const ConvProblem& problem)
{
    if((problem.spatialRank != 2 && problem.spatialRank != 3) || isOneD(problem))
    {
        return false;
    }
    if(problem.groups > 1 && problem.channelsPerGroup() < MIN_DX_CHANNELS_PER_GROUP)
    {
        return false;
    }
    return launchFits(problem);
}

bool isVariantOf(const KernelDefinition& kernel, const ConvProblem& problem)
{
    return kernel.getStringMetadata(std::string(FAMILY_FIELD)) == FAMILY
           && kernel.getStringMetadata(std::string(DTYPE_FIELD))
                  == data_objects::EnumNameDataType(problem.dtype)
           && kernel.getStringMetadata(std::string(LAYOUT_FIELD)) == layoutName(problem.layout)
           && kernel.getIntMetadata(std::string(TILE_N_FIELD)) == tileN(problem);
}

const std::vector<KernelArgument>& kernelSignature(bool hasBias)
{
    static const KernelArgument s_buffer{
        "global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, ""};
    static const KernelArgument s_scalar{"by_value", static_cast<uint32_t>(sizeof(int)), 0, ""};
    const auto make = [](size_t buffers) {
        std::vector<KernelArgument> signature(buffers, s_buffer);
        // N, C, Di, Hi, Wi, K, Z, Y, X, Do, Ho, Wo, sd, sh, sw, pd, ph, pw, dd, dh, dw, groups.
        signature.insert(signature.end(), 22, s_scalar);
        return signature;
    };
    static const std::vector<KernelArgument> s_plain = make(3);
    static const std::vector<KernelArgument> s_bias = make(4);
    return hasBias ? s_bias : s_plain;
}

void addCompileOptions(compilation::KernelCompileOptions& options,
                       const ConvProblem& problem,
                       bool hasBias)
{
    options.add("CONV_DTYPE", dtypeCode(problem.dtype));
    options.add("CONV_CHANNELS_LAST", problem.layout == Layout::CHANNELS_LAST ? 1 : 0);
    options.add("TILE_N", static_cast<int>(tileN(problem)));
    if(hasBias)
    {
        options.add("CONV_HAS_BIAS", 1);
    }
}

void launch(const compilation::IRunnableKernel& kernel,
            hipStream_t stream,
            const void* dy,
            const void* w,
            void* dx,
            const void* bias,
            bool hasBias,
            const ConvProblem& p)
{
    // The kernel is 3-D; a 2-D problem carries depth 1, depth stride and dilation 1 and depth
    // padding 0. In the forward view, c is the dx channel count, k the dy one, `in` dx and
    // `out` dy.
    const auto run = [&](auto&&... buffers) {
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
                      p.groups);
    };
    if(hasBias)
    {
        run(dy, w, dx, bias);
    }
    else
    {
        run(dy, w, dx);
    }
}

void addProblemLaunchValues(MetadataValues& values, const ConvProblem& problem)
{
    values[std::string(N_VALUE)] = int64_t{problem.n};
    values[std::string(C_VALUE)] = int64_t{problem.c};
    values[std::string(K_VALUE)] = int64_t{problem.k};
    values[std::string(GROUPS_VALUE)] = int64_t{problem.groups};
    for(size_t slot = firstSlot(problem.spatialRank); slot < 3; ++slot)
    {
        values[std::string(IN_VALUES[slot])] = int64_t{problem.in[slot]};
        values[std::string(FILTER_VALUES[slot])] = int64_t{problem.filter[slot]};
        values[std::string(OUT_VALUES[slot])] = int64_t{problem.out[slot]};
        values[std::string(PAD_VALUES[slot])] = int64_t{problem.pad[slot]};
        values[std::string(STRIDE_VALUES[slot])] = int64_t{problem.stride[slot]};
        values[std::string(DILATION_VALUES[slot])] = int64_t{problem.dilation[slot]};
    }
}

std::vector<std::string_view> problemLaunchValueNames(int spatialRank)
{
    std::vector<std::string_view> names{N_VALUE, C_VALUE, K_VALUE, GROUPS_VALUE};
    const auto first = static_cast<std::ptrdiff_t>(firstSlot(spatialRank));
    for(const auto* axisNames :
        {&IN_VALUES, &FILTER_VALUES, &OUT_VALUES, &PAD_VALUES, &STRIDE_VALUES, &DILATION_VALUES})
    {
        names.insert(names.end(), axisNames->begin() + first, axisNames->end());
    }
    return names;
}

ConvProblem readProblemLaunchValues(const SavedLaunchInputs& inputs, int spatialRank)
{
    constexpr int64_t INT_MAX_VALUE = std::numeric_limits<int>::max();
    const auto positive = [&inputs](std::string_view name) {
        return static_cast<int>(requireLaunchInt(inputs, name, 1, INT_MAX_VALUE));
    };

    ConvProblem problem;
    problem.spatialRank = spatialRank;
    problem.n = positive(N_VALUE);
    problem.c = positive(C_VALUE);
    problem.k = positive(K_VALUE);
    problem.groups = positive(GROUPS_VALUE);
    for(size_t slot = firstSlot(spatialRank); slot < 3; ++slot)
    {
        problem.in[slot] = positive(IN_VALUES[slot]);
        problem.filter[slot] = positive(FILTER_VALUES[slot]);
        problem.out[slot] = positive(OUT_VALUES[slot]);
        problem.pad[slot]
            = static_cast<int>(requireLaunchInt(inputs, PAD_VALUES[slot], 0, INT_MAX_VALUE));
        problem.stride[slot] = positive(STRIDE_VALUES[slot]);
        problem.dilation[slot] = positive(DILATION_VALUES[slot]);
    }

    if(problem.c % problem.groups != 0 || problem.k % problem.groups != 0 || !launchFits(problem))
    {
        serialization::refuseIngestorPlan(
            serialization::IngestorPlanRefusal::INCOMPATIBLE,
            "launch values of dispatch '" + inputs.dispatchSymbol
                + "' give groups that do not divide 'c' and 'k', or a grid beyond the launch "
                  "limits");
    }
    return problem;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_rdna::dgrad_fma

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
