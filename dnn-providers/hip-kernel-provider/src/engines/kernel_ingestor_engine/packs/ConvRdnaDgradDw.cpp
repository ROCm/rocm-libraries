// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include "engines/kernel_ingestor_engine/packs/ConvRdnaDgradDw.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <string>

#include "engines/kernel_ingestor_engine/IngestorLaunchRestore.hpp"
#include "engines/kernel_ingestor_engine/serialization/IngestorPlanRefusal.hpp"

namespace hip_kernel_provider::kernel_ingestor_engine::conv_rdna::dgrad_dw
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
constexpr std::string_view SPECIALIZED_VARIANT = "specialized";
constexpr std::string_view GENERIC_VARIANT = "generic";

constexpr std::string_view N_VALUE = "n";
constexpr std::string_view C_VALUE = "c";
constexpr std::string_view K_VALUE = "k";
// Per spatial axis (depth, height, width).
constexpr std::array<std::string_view, 3> IN_VALUES{"in_d", "in_h", "in_w"};
constexpr std::array<std::string_view, 3> FILTER_VALUES{"filter_d", "filter_h", "filter_w"};
constexpr std::array<std::string_view, 3> OUT_VALUES{"out_d", "out_h", "out_w"};
constexpr std::array<std::string_view, 3> PAD_VALUES{"pad_d", "pad_h", "pad_w"};
constexpr std::array<std::string_view, 3> STRIDE_VALUES{"stride_d", "stride_h", "stride_w"};
constexpr std::array<std::string_view, 3> DILATION_VALUES{"dilation_d", "dilation_h", "dilation_w"};
constexpr std::string_view GENERIC_VALUE = "generic";
constexpr std::string_view TILE_Q_VALUE = "tile_q";

/// A specialized shape: filter width and stride along the width axis.
struct Shape
{
    int filterW;
    int stride;
};

// Must match the hip_conv_dgrad_dw_rdna and hip_conv_dgrad_bias_dw_rdna configs: k = 12 at
// stride 2 (BigVGAN-style 2x upsampling), k = 29 / 43 at stride 2 / 3 (Hann resamplers), k = 7
// at stride 1.
constexpr std::array<Shape, 4> SHAPES{{{12, 2}, {29, 2}, {43, 3}, {7, 1}}};

// Must match kernels/ConvDgradDepthwise.cpp.
// The specialized grid puts channels on y and the batch on z.
constexpr int64_t MAX_GRID_YZ = 0xffff;
constexpr int64_t MAX_GRID_X_ITEMS = 0x7fffffff;
// The generic kernel walks dx in a grid-stride loop.
constexpr int64_t MAX_GENERIC_BLOCKS = int64_t{1} << 20;

int64_t ceilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

/// Output phases per lane: one was fastest in fp32 on gfx1151; in fp16 / bf16 two, written
/// with one vector store (MIOpen's ConvHipDirectDepthwiseBwd1d).
int tileQOf(data_objects::DataType dtype)
{
    return dtype == data_objects::DataType::FLOAT ? 1 : 2;
}

bool launchFits(const ConvProblem& problem, const Geometry& geometry)
{
    if(geometry.generic)
    {
        return true;
    }
    // The specialized kernel indexes dx positions as int, up to stride x (dx length + padding)
    // rounded up to a whole block of lanes.
    const int64_t lastPosition
        = int64_t{problem.stride[2]} * gridXBlocks(problem, geometry) * BLOCK_SIZE * geometry.tileQ;
    return problem.c <= MAX_GRID_YZ && problem.n <= MAX_GRID_YZ
           && gridXBlocks(problem, geometry) * BLOCK_SIZE <= MAX_GRID_X_ITEMS
           && lastPosition <= std::numeric_limits<int>::max();
}

/// A 1-D problem the specialized kernel takes: NCL (unit outer spatial axes), K == C,
/// dilation 1, a built filter width and stride, and a grid within the limits.
bool isSpecialized(const ConvProblem& problem)
{
    if(problem.layout != Layout::CHANNELS_FIRST || problem.k != problem.c
       || problem.dilation[2] != 1)
    {
        return false;
    }
    for(size_t axis = 0; axis < 2; ++axis)
    {
        if(problem.in[axis] != 1 || problem.out[axis] != 1 || problem.filter[axis] != 1
           || problem.pad[axis] != 0)
        {
            return false;
        }
    }
    const bool built = std::any_of(SHAPES.begin(), SHAPES.end(), [&problem](const Shape& shape) {
        return problem.filter[2] == shape.filterW && problem.stride[2] == shape.stride;
    });
    return built && launchFits(problem, Geometry{false, tileQOf(problem.dtype)});
}

/// Whether @p geometry is one the bundles build.
bool isBuiltGeometry(const Geometry& geometry)
{
    return geometry.generic ? geometry.tileQ == 1 : (geometry.tileQ == 1 || geometry.tileQ == 2);
}

/// The DW_DTYPE of both kernels for a dtype.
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
        return Geometry{false, tileQOf(problem.dtype)};
    }
    return Geometry{true, 1};
}

/// The specialized kernel covers the phases q of dx (length in[2], padding pad[2]), tileQ per
/// lane; the generic one covers every dx element in a grid-stride loop.
int64_t gridXBlocks(const ConvProblem& problem, const Geometry& geometry)
{
    if(geometry.generic)
    {
        const int64_t total
            = int64_t{problem.n} * problem.c * problem.in[0] * problem.in[1] * problem.in[2];
        return std::min(ceilDiv(total, BLOCK_SIZE), MAX_GENERIC_BLOCKS);
    }
    const int64_t phases = ceilDiv(int64_t{problem.in[2]} + problem.pad[2], problem.stride[2]);
    return ceilDiv(ceilDiv(phases, geometry.tileQ), BLOCK_SIZE);
}

int64_t gridYBlocks(const ConvProblem& problem, const Geometry& geometry)
{
    return geometry.generic ? 1 : problem.c;
}

int64_t gridZBlocks(const ConvProblem& problem, const Geometry& geometry)
{
    return geometry.generic ? 1 : problem.n;
}

bool serves(const ConvProblem& problem)
{
    return problem.groups >= 2 && problem.groups == problem.c && problem.k % problem.c == 0;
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
    if(geometryOf(problem).generic)
    {
        return kernel.getStringMetadata(std::string(VARIANT_FIELD)) == GENERIC_VARIANT;
    }
    return kernel.getStringMetadata(std::string(VARIANT_FIELD)) == SPECIALIZED_VARIANT
           && kernel.getIntMetadata(std::string(FILTER_W_FIELD)) == problem.filter[2]
           && kernel.getIntMetadata(std::string(STRIDE_FIELD)) == problem.stride[2];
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
    // Specialized: C, Li (dy length), Lo (dx length), P. Generic: N, C, Di, Hi, Wi, K, Do, Ho,
    // Wo, Z, Y, X, sd, sh, sw, pd, ph, pw, dd, dh, dw.
    static const std::vector<KernelArgument> s_specialized = make(3, 4);
    static const std::vector<KernelArgument> s_generic = make(3, 21);
    static const std::vector<KernelArgument> s_specializedBias = make(4, 4);
    static const std::vector<KernelArgument> s_genericBias = make(4, 21);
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
    options.add("DW_DTYPE", dtypeCode(problem.dtype));
    if(geometry.generic)
    {
        options.add("DW_GENERIC", 1);
        options.add("DW_CHANNELS_LAST", problem.layout == Layout::CHANNELS_LAST ? 1 : 0);
    }
    else
    {
        options.add("DW_K", problem.filter[2]);
        options.add("DW_S", problem.stride[2]);
        options.add("DW_TW", geometry.tileQ);
    }
    if(hasBias)
    {
        options.add("DW_HAS_BIAS", 1);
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
                          p.in[0],
                          p.in[1],
                          p.in[2],
                          p.k,
                          p.out[0],
                          p.out[1],
                          p.out[2],
                          p.filter[0],
                          p.filter[1],
                          p.filter[2],
                          p.stride[0],
                          p.stride[1],
                          p.stride[2],
                          p.pad[0],
                          p.pad[1],
                          p.pad[2],
                          p.dilation[0],
                          p.dilation[1],
                          p.dilation[2]);
            return;
        }
        // Filter width and stride are compiled into the specialized variant; in the forward
        // view, out is the dy length and in the dx length.
        kernel.launch(stream, buffers..., p.c, p.out[2], p.in[2], p.pad[2]);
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
    values[std::string(GENERIC_VALUE)] = int64_t{geometry.generic ? 1 : 0};
    values[std::string(TILE_Q_VALUE)] = int64_t{geometry.tileQ};
    for(size_t axis = 0; axis < 3; ++axis)
    {
        values[std::string(IN_VALUES[axis])] = int64_t{problem.in[axis]};
        values[std::string(FILTER_VALUES[axis])] = int64_t{problem.filter[axis]};
        values[std::string(OUT_VALUES[axis])] = int64_t{problem.out[axis]};
        values[std::string(PAD_VALUES[axis])] = int64_t{problem.pad[axis]};
        values[std::string(STRIDE_VALUES[axis])] = int64_t{problem.stride[axis]};
        values[std::string(DILATION_VALUES[axis])] = int64_t{problem.dilation[axis]};
    }
}

std::vector<std::string_view> problemLaunchValueNames()
{
    std::vector<std::string_view> names{N_VALUE, C_VALUE, K_VALUE, GENERIC_VALUE, TILE_Q_VALUE};
    for(const auto* axisNames :
        {&IN_VALUES, &FILTER_VALUES, &OUT_VALUES, &PAD_VALUES, &STRIDE_VALUES, &DILATION_VALUES})
    {
        names.insert(names.end(), axisNames->begin(), axisNames->end());
    }
    return names;
}

SavedProblem readProblemLaunchValues(const SavedLaunchInputs& inputs)
{
    constexpr int64_t INT_MAX_VALUE = std::numeric_limits<int>::max();
    const auto positive = [&inputs](std::string_view name) {
        return static_cast<int>(requireLaunchInt(inputs, name, 1, INT_MAX_VALUE));
    };

    SavedProblem saved;
    auto& problem = saved.problem;
    problem.spatialRank = 3;
    problem.n = positive(N_VALUE);
    problem.c = positive(C_VALUE);
    problem.k = positive(K_VALUE);
    problem.groups = problem.c;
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
    auto& geometry = saved.geometry;
    geometry.generic = requireLaunchInt(inputs, GENERIC_VALUE, 0, 1) == 1;
    geometry.tileQ = static_cast<int>(requireLaunchInt(inputs, TILE_Q_VALUE, 1, 2));

    if(problem.k % problem.c != 0 || !isBuiltGeometry(geometry) || !launchFits(problem, geometry))
    {
        serialization::refuseIngestorPlan(
            serialization::IngestorPlanRefusal::INCOMPATIBLE,
            "launch values of dispatch '" + inputs.dispatchSymbol
                + "' give a K that is not a multiple of C, a geometry the engine does not "
                  "build, or a grid beyond the launch limits");
    }
    return saved;
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::conv_rdna::dgrad_dw

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
