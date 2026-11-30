// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include "engines/kernel_ingestor_engine/packs/ConvRdnaDgradFma1d.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <string>

#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv_rdna::dgrad_fma_1d
{

namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_plugin_sdk::ingestor::KernelArgument;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MetadataValues;
using hipdnn_plugin_sdk::ingestor::SavedLaunchInputs;

namespace
{

constexpr std::string_view FAMILY_FIELD = "kernel_family";
constexpr std::string_view VARIANT_FIELD = "variant";
constexpr std::string_view DTYPE_FIELD = "dtype";
constexpr std::string_view LAYOUT_FIELD = "layout";
constexpr std::string_view FILTER_W_FIELD = "filter_w";
constexpr std::string_view STRIDE_FIELD = "stride";
constexpr std::string_view CHANNELS_PER_WAVE_FIELD = "channels_per_wave";
constexpr std::string_view SPECIALIZED_VARIANT = "specialized";
constexpr std::string_view GENERIC_VARIANT = "generic";

constexpr std::string_view N_VALUE = "n";
constexpr std::string_view C_VALUE = "c";
constexpr std::string_view K_VALUE = "k";
constexpr std::string_view GROUPS_VALUE = "groups";
constexpr std::string_view IN_W_VALUE = "in_w";
constexpr std::string_view FILTER_W_VALUE = "filter_w";
constexpr std::string_view OUT_W_VALUE = "out_w";
constexpr std::string_view PAD_W_VALUE = "pad_w";
constexpr std::string_view STRIDE_W_VALUE = "stride_w";
constexpr std::string_view DILATION_W_VALUE = "dilation_w";
constexpr std::string_view GENERIC_VALUE = "generic";
constexpr std::string_view Q_PER_LANE_VALUE = "q_per_lane";
constexpr std::string_view CHANNELS_PER_WAVE_VALUE = "channels_per_wave";

/// The width axis of ConvProblem's right-aligned spatial slots.
constexpr size_t W = 2;

/// A specialized shape: filter width and stride.
struct Shape
{
    int filterW;
    int stride;
};

// Must match the hip_conv_dgrad_fma_1d_rdna and hip_conv_dgrad_bias_fma_1d_rdna configs: the
// ConvTranspose1d shapes of audio decoders and vocoders (MIOpen's
// ConvHipImplicitGemmFmaBwdData1d measurements).
constexpr std::array<Shape, 4> SHAPES{{{16, 8}, {8, 4}, {4, 2}, {9, 5}}};

// Must match kernels/ConvDgradFma1d.cpp.
constexpr int64_t WAVES = 8;
constexpr int64_t LANES = 32;
// The specialized grid puts dx channel tiles on y and the batch on z.
constexpr int64_t MAX_GRID_YZ = 0xffff;
constexpr int64_t MAX_GRID_X_ITEMS = 0x7fffffff;
// The generic kernel walks dx in a grid-stride loop.
constexpr int64_t MAX_GENERIC_BLOCKS = int64_t{1} << 20;

int64_t ceilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

/// The tile of MIOpen's GetTiles() for the workspace-free modes: two q per lane, 8 channels per
/// wave up to stride 4 and 4 above; with 16-bit weights read in place, 4 q x 2 channels for an
/// odd filter width and at most 128 weight words per wave; fewer channels for a layer with few
/// dx channels.
Geometry specializedTile(const ConvProblem& problem)
{
    Geometry tile{false, 2, problem.stride[W] <= 4 ? 8 : 4};
    if(problem.dtype != data_objects::DataType::FLOAT)
    {
        const int k = problem.filter[W];
        if(k % 2 != 0)
        {
            tile.qPerLane = 4;
            tile.channelsPerWave = 2;
        }
        while(tile.channelsPerWave > 1 && tile.channelsPerWave * ((k + 1) / 2) > 128)
        {
            tile.channelsPerWave /= 2;
        }
    }
    while(tile.channelsPerWave > 1 && WAVES * (tile.channelsPerWave / 2) >= problem.c)
    {
        tile.channelsPerWave /= 2;
    }
    return tile;
}

bool launchFits(const ConvProblem& problem, const Geometry& geometry)
{
    if(geometry.generic)
    {
        return true;
    }
    // The specialized kernel indexes dx positions as int, up to stride x the q its grid covers.
    const int64_t blocks = gridXBlocks(problem, geometry);
    const int64_t lastPosition = int64_t{problem.stride[W]} * blocks * LANES * geometry.qPerLane;
    return gridYBlocks(problem, geometry) <= MAX_GRID_YZ && problem.n <= MAX_GRID_YZ
           && blocks * BLOCK_SIZE <= MAX_GRID_X_ITEMS
           && lastPosition <= std::numeric_limits<int>::max();
}

/// A 1-D problem: rank 3, or unit outer spatial axes with no padding along them.
bool isOneD(const ConvProblem& problem)
{
    if(problem.spatialRank > 2)
    {
        return false;
    }
    for(size_t axis = 0; axis < W; ++axis)
    {
        if(problem.in[axis] != 1 || problem.out[axis] != 1 || problem.filter[axis] != 1
           || problem.pad[axis] != 0)
        {
            return false;
        }
    }
    return true;
}

/// NCL, groups == 1, dilation 1, a built filter width and stride, and a grid within the limits.
bool isSpecialized(const ConvProblem& problem)
{
    if(problem.layout != Layout::CHANNELS_FIRST || problem.groups != 1 || problem.dilation[W] != 1)
    {
        return false;
    }
    const bool built = std::any_of(SHAPES.begin(), SHAPES.end(), [&problem](const Shape& shape) {
        return problem.filter[W] == shape.filterW && problem.stride[W] == shape.stride;
    });
    return built && launchFits(problem, specializedTile(problem));
}

/// Whether @p geometry is one the bundles build.
bool isBuiltGeometry(const Geometry& geometry)
{
    if(geometry.generic)
    {
        return geometry.qPerLane == 1 && geometry.channelsPerWave == 1;
    }
    const int c = geometry.channelsPerWave;
    return (geometry.qPerLane == 2 || geometry.qPerLane == 4)
           && (c == 1 || c == 2 || c == 4 || c == 8);
}

/// The CT_DTYPE of both kernels for a dtype.
int dtypeCode(data_objects::DataType dtype)
{
    if(dtype == data_objects::DataType::FLOAT)
    {
        return 0;
    }
    return dtype == data_objects::DataType::HALF ? 1 : 2;
}

} // namespace

Geometry geometryOf(const ConvProblem& problem)
{
    if(isSpecialized(problem))
    {
        return specializedTile(problem);
    }
    return Geometry{true, 1, 1};
}

/// The specialized kernel covers the phases q of dx (length in[W], padding pad[W]), 32 x
/// qPerLane per block; the generic one covers every dx element in a grid-stride loop.
int64_t gridXBlocks(const ConvProblem& problem, const Geometry& geometry)
{
    if(geometry.generic)
    {
        const int64_t total = int64_t{problem.n} * problem.c * problem.in[W];
        return std::min(ceilDiv(total, BLOCK_SIZE), MAX_GENERIC_BLOCKS);
    }
    const int64_t phases = ceilDiv(int64_t{problem.in[W]} + problem.pad[W], problem.stride[W]);
    return ceilDiv(phases, LANES * geometry.qPerLane);
}

int64_t gridYBlocks(const ConvProblem& problem, const Geometry& geometry)
{
    return geometry.generic ? 1 : ceilDiv(problem.c, WAVES * geometry.channelsPerWave);
}

int64_t gridZBlocks(const ConvProblem& problem, const Geometry& geometry)
{
    return geometry.generic ? 1 : problem.n;
}

bool serves(const ConvProblem& problem)
{
    return isOneD(problem) && (problem.groups == 1 || problem.channelsPerGroup() >= 2)
           && problem.k % problem.groups == 0;
}

bool isVariantOf(const KernelDefinition& kernel, const ConvProblem& problem)
{
    if(kernel.getStringMetadata(std::string(FAMILY_FIELD)) != FAMILY
       || kernel.getStringMetadata(std::string(DTYPE_FIELD))
              != data_objects::EnumNameDataType(problem.dtype)
       || kernel.getStringMetadata(std::string(LAYOUT_FIELD)) != layoutName(problem.layout))
    {
        return false;
    }
    const auto geometry = geometryOf(problem);
    if(geometry.generic)
    {
        return kernel.getStringMetadata(std::string(VARIANT_FIELD)) == GENERIC_VARIANT;
    }
    return kernel.getStringMetadata(std::string(VARIANT_FIELD)) == SPECIALIZED_VARIANT
           && kernel.getIntMetadata(std::string(FILTER_W_FIELD)) == problem.filter[W]
           && kernel.getIntMetadata(std::string(STRIDE_FIELD)) == problem.stride[W]
           && kernel.getIntMetadata(std::string(CHANNELS_PER_WAVE_FIELD))
                  == geometry.channelsPerWave;
}

const std::vector<KernelArgument>& kernelSignature(const Geometry& geometry, bool hasBias)
{
    static const KernelArgument s_buffer{
        "global_buffer", static_cast<uint32_t>(sizeof(void*)), 0, ""};
    static const KernelArgument s_scalar{"by_value", static_cast<uint32_t>(sizeof(int)), 0, ""};
    const auto make = [](size_t buffers, size_t scalars) {
        std::vector<KernelArgument> signature(buffers, s_buffer);
        signature.insert(signature.end(), scalars, s_scalar);
        return signature;
    };
    // Specialized: dy channels, dx channels, dy length, dx length, padding. Generic: N, C, K,
    // groups, dx length, dy length, filter width, stride, padding, dilation.
    static const std::vector<KernelArgument> s_specialized = make(3, 5);
    static const std::vector<KernelArgument> s_generic = make(3, 10);
    static const std::vector<KernelArgument> s_specializedBias = make(4, 5);
    static const std::vector<KernelArgument> s_genericBias = make(4, 10);
    if(geometry.generic)
    {
        return hasBias ? s_genericBias : s_generic;
    }
    return hasBias ? s_specializedBias : s_specialized;
}

void addCompileOptions(compilation::KernelCompileOptions& options,
                       const ConvProblem& problem,
                       const Geometry& geometry,
                       bool hasBias)
{
    options.add("CT_DTYPE", dtypeCode(problem.dtype));
    if(geometry.generic)
    {
        options.add("CT_GENERIC", 1);
        options.add("CT_CHANNELS_LAST", problem.layout == Layout::CHANNELS_LAST ? 1 : 0);
    }
    else
    {
        options.add("CT_K", problem.filter[W]);
        options.add("CT_S", problem.stride[W]);
        options.add("CT_QR", geometry.qPerLane);
        options.add("CT_CO_W", geometry.channelsPerWave);
        options.add("CT_WS", problem.dtype == data_objects::DataType::FLOAT ? 1 : 0);
    }
    if(hasBias)
    {
        options.add("CT_HAS_BIAS", 1);
    }
}

void launch(const compilation::IRunnableKernel& kernel,
            hipStream_t stream,
            const void* dy,
            const void* w,
            void* dx,
            const void* bias,
            bool hasBias,
            const ConvProblem& p,
            const Geometry& geometry)
{
    const auto run = [&](auto&&... buffers) {
        if(geometry.generic)
        {
            kernel.launch(stream,
                          buffers...,
                          p.n,
                          p.c,
                          p.k,
                          p.groups,
                          p.in[W],
                          p.out[W],
                          p.filter[W],
                          p.stride[W],
                          p.pad[W],
                          p.dilation[W]);
            return;
        }
        // Filter width, stride and tile are compiled into the specialized variant; in the
        // forward view, k is the dy channel count and c the dx channel count.
        kernel.launch(stream, buffers..., p.k, p.c, p.out[W], p.in[W], p.pad[W]);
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

void addProblemLaunchValues(MetadataValues& values,
                            const ConvProblem& problem,
                            const Geometry& geometry)
{
    values[std::string(N_VALUE)] = int64_t{problem.n};
    values[std::string(C_VALUE)] = int64_t{problem.c};
    values[std::string(K_VALUE)] = int64_t{problem.k};
    values[std::string(GROUPS_VALUE)] = int64_t{problem.groups};
    values[std::string(IN_W_VALUE)] = int64_t{problem.in[W]};
    values[std::string(FILTER_W_VALUE)] = int64_t{problem.filter[W]};
    values[std::string(OUT_W_VALUE)] = int64_t{problem.out[W]};
    values[std::string(PAD_W_VALUE)] = int64_t{problem.pad[W]};
    values[std::string(STRIDE_W_VALUE)] = int64_t{problem.stride[W]};
    values[std::string(DILATION_W_VALUE)] = int64_t{problem.dilation[W]};
    values[std::string(GENERIC_VALUE)] = int64_t{geometry.generic ? 1 : 0};
    values[std::string(Q_PER_LANE_VALUE)] = int64_t{geometry.qPerLane};
    values[std::string(CHANNELS_PER_WAVE_VALUE)] = int64_t{geometry.channelsPerWave};
}

std::vector<std::string_view> problemLaunchValueNames()
{
    return {N_VALUE,
            C_VALUE,
            K_VALUE,
            GROUPS_VALUE,
            IN_W_VALUE,
            FILTER_W_VALUE,
            OUT_W_VALUE,
            PAD_W_VALUE,
            STRIDE_W_VALUE,
            DILATION_W_VALUE,
            GENERIC_VALUE,
            Q_PER_LANE_VALUE,
            CHANNELS_PER_WAVE_VALUE};
}

SavedProblem readProblemLaunchValues(const SavedLaunchInputs& inputs)
{
    constexpr int64_t INT_MAX_VALUE = std::numeric_limits<int>::max();
    const auto positive = [&inputs](std::string_view name) {
        return static_cast<int>(requireLaunchInt(inputs, name, 1, INT_MAX_VALUE));
    };

    SavedProblem saved;
    auto& problem = saved.problem;
    problem.spatialRank = 1;
    problem.n = positive(N_VALUE);
    problem.c = positive(C_VALUE);
    problem.k = positive(K_VALUE);
    problem.groups = positive(GROUPS_VALUE);
    problem.in[W] = positive(IN_W_VALUE);
    problem.filter[W] = positive(FILTER_W_VALUE);
    problem.out[W] = positive(OUT_W_VALUE);
    problem.pad[W] = static_cast<int>(requireLaunchInt(inputs, PAD_W_VALUE, 0, INT_MAX_VALUE));
    problem.stride[W] = positive(STRIDE_W_VALUE);
    problem.dilation[W] = positive(DILATION_W_VALUE);
    auto& geometry = saved.geometry;
    geometry.generic = requireLaunchInt(inputs, GENERIC_VALUE, 0, 1) == 1;
    geometry.qPerLane = static_cast<int>(requireLaunchInt(inputs, Q_PER_LANE_VALUE, 1, 4));
    geometry.channelsPerWave
        = static_cast<int>(requireLaunchInt(inputs, CHANNELS_PER_WAVE_VALUE, 1, 8));

    if(problem.c % problem.groups != 0 || problem.k % problem.groups != 0
       || !isBuiltGeometry(geometry) || !launchFits(problem, geometry))
    {
        serialization::refuseIngestorPlan(
            serialization::IngestorPlanRefusal::INCOMPATIBLE,
            "launch values of dispatch '" + inputs.dispatchSymbol
                + "' give channels that are not multiples of the group count, a geometry the "
                  "engine does not build, or a grid beyond the launch limits");
    }
    return saved;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_rdna::dgrad_fma_1d

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
