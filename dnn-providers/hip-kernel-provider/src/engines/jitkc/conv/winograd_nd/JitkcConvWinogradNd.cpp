// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/winograd_nd/JitkcConvWinogradNd.hpp"
#include "engines/kernel_ingestor_engine/packs/PackFeatures.hpp"

/**
 * @file JitkcConvWinogradNd.cpp
 * @brief jitkc:conv_winograd_nd_fwd (JitkcConvWinogradNd.hpp): the gate, the chunked plan and the
 *        engine's spec. JIT only; the descriptor comes from the kernel's hkp_engine.cmake.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;

constexpr int64_t INT_LIMIT = std::numeric_limits<int32_t>::max();
/// Winograd positions of F(2,3): the 4x4 transformed tile.
constexpr int64_t POSITIONS = 16;

int64_t divUp(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

int64_t alignUp(int64_t value)
{
    return divUp(value, WORKSPACE_ALIGNMENT) * WORKSPACE_ALIGNMENT;
}

void say(std::string* why, const std::string& text)
{
    if(why != nullptr)
    {
        *why = text;
    }
}

std::optional<int64_t> intField(const KernelDefinition& kernel, const char* name)
{
    const auto value = kernel.tryGetMetadata(name);
    if(!value.has_value())
    {
        return std::nullopt;
    }
    if(const auto* i = std::get_if<int64_t>(&*value))
    {
        return *i;
    }
    return std::nullopt;
}

std::optional<std::string> stringField(const KernelDefinition& kernel, const char* name)
{
    const auto value = kernel.tryGetMetadata(name);
    if(!value.has_value())
    {
        return std::nullopt;
    }
    if(const auto* s = std::get_if<std::string>(&*value))
    {
        return *s;
    }
    return std::nullopt;
}

/// Every pointer param: the graph's tensors and the workspace regions.
std::vector<PointerBinding> ndPointers()
{
    return {{"x", ConvOperand::X, {}},
            {"w", ConvOperand::W, {}},
            {"y", ConvOperand::Y, {}},
            {"u", {}, "u"},
            {"v", {}, "v"},
            {"mw", {}, "m"}};
}

/// One launch of @p stage ("main": the UKD's own vector) over the chunk of @p tiles tiles that
/// starts at global tile @p first.
ConvLaunch ndLaunch(
    const std::string& label, const char* stage, int64_t first, int64_t tiles, int64_t perImage)
{
    ConvLaunch launch;
    launch.label = label;
    if(std::string_view(stage) != "main")
    {
        launch.knobs = {{"stage", std::string(stage)}};
    }
    launch.pointers = ndPointers();
    launch.ints = {{"n0", first / perImage}, {"r0", first % perImage}, {"tiles", tiles}};
    return launch;
}

} // namespace

std::string winogradNdAdmits(const ConvProblem& problem, std::string_view gcnArchName)
{
    if(hipdnn_plugin_sdk::stripArchFeatures(gcnArchName) != "gfx1250")
    {
        return "gfx1250 only (its exact-fp32 16x16x4 WMMA)";
    }
    if(problem.direction != ConvDirection::FORWARD)
    {
        return "forward only";
    }
    if(problem.spatialRank != 2)
    {
        return "not a 2-D convolution";
    }
    if(problem.dataType != DataType::FLOAT)
    {
        return "FLOAT only";
    }
    for(size_t axis = 1; axis < SPATIAL_DIMS; ++axis)
    {
        if(problem.filter[axis] != 3)
        {
            return "not a 3x3 filter";
        }
        if(problem.stride[axis] != 1)
        {
            return "a stride other than 1";
        }
    }
    if(problem.dilation[1] == 1 && problem.dilation[2] == 1)
    {
        return "unit dilation (the winograd engines serve it)";
    }
    if(problem.groups > (int64_t{65535} / POSITIONS))
    {
        return "more than 4095 groups (the GEMM's grid z is 16 a group)";
    }
    if(problem.c > INT_LIMIT - 128 || problem.k > INT_LIMIT - 128)
    {
        return "a channel count within 128 of 2^31";
    }
    if(!winogradNdTiling(problem).has_value())
    {
        return "a tile count past 64 bits";
    }
    return {};
}

std::optional<WinogradNdTiling> winogradNdTiling(const ConvProblem& problem)
{
    WinogradNdTiling t;
    const auto classes
        = [](int64_t dilation, int64_t extent) { return std::min(dilation, extent); };
    const auto tilesAlong
        = [](int64_t dilation, int64_t extent) { return divUp(divUp(extent, dilation), 2); };
    const int64_t ph = problem.out[1];
    const int64_t pw = problem.out[2];
    const int64_t dh = problem.dilation[1];
    const int64_t dw = problem.dilation[2];
    if(ph < 1 || pw < 1 || dh < 1 || dw < 1)
    {
        return std::nullopt;
    }
    t.rh = classes(dh, ph);
    t.rw = classes(dw, pw);
    const auto ath = pack_features::checkedMultiply(t.rh, tilesAlong(dh, ph));
    const auto atw = pack_features::checkedMultiply(t.rw, tilesAlong(dw, pw));
    if(!ath.has_value() || !atw.has_value())
    {
        return std::nullopt;
    }
    t.ath = *ath;
    t.atw = *atw;
    const auto perImage = pack_features::checkedMultiply(t.ath, t.atw);
    const auto total
        = perImage.has_value() ? pack_features::checkedMultiply(problem.n, *perImage) : perImage;
    if(!total.has_value())
    {
        return std::nullopt;
    }
    t.perImage = *perImage;
    t.total = *total;
    return t;
}

std::optional<WinogradNdConfig> winogradNdConfigOf(const KernelDefinition& kernel)
{
    WinogradNdConfig config;
    const auto dtype = stringField(kernel, "dtype");
    const auto bm = intField(kernel, "gemm_bm");
    const auto chunk = intField(kernel, "chunk");
    if(!dtype.has_value() || !bm.has_value() || !chunk.has_value())
    {
        return std::nullopt;
    }
    config.dtype = *dtype;
    config.gemmBm = *bm;
    config.chunk = *chunk;
    return config;
}

ConvPlan winogradNdPlan(const ConvProblem& problem,
                        const WinogradNdConfig& config,
                        int64_t limitBytes,
                        std::string* why)
{
    ConvPlan plan;
    if(config.dtype != "f32" || (config.gemmBm != 64 && config.gemmBm != 128) || config.chunk < 1
       || config.chunk > INT_LIMIT - 128)
    {
        say(why, "not a conv_winograd_nd config (f32, gemm_bm 64 or 128, a positive chunk)");
        return plan;
    }
    const auto tiling = winogradNdTiling(problem);
    if(!tiling.has_value() || problem.groups < 1 || problem.c % problem.groups != 0
       || problem.k % problem.groups != 0)
    {
        say(why, "a tile count past 64 bits");
        return plan;
    }
    const int64_t cgi = problem.c / problem.groups;
    const int64_t cgo = problem.k / problem.groups;
    const auto uBytes
        = pack_features::checkedProduct({problem.groups, POSITIONS, cgo, cgi, int64_t{4}});
    // V and M bytes a tile: every input and output channel's 16 positions, f32.
    const auto tileBytes
        = pack_features::checkedProduct({problem.c + problem.k, POSITIONS, int64_t{4}});
    if(!uBytes.has_value() || !tileBytes.has_value()
       || *uBytes > limitBytes - 2 * WORKSPACE_ALIGNMENT)
    {
        say(why, "the transformed filter does not fit the workspace limit");
        return plan;
    }
    // U, V and M each start at a WORKSPACE_ALIGNMENT boundary: V and M round up by less than one each.
    const int64_t room = limitBytes - alignUp(*uBytes) - 2 * WORKSPACE_ALIGNMENT;
    const int64_t capacity = room > 0 ? room / *tileBytes : 0;
    const int64_t tiles = std::min({tiling->total, config.chunk, capacity});
    if(tiles < 1)
    {
        say(why, "no tile's V and M fit the workspace limit");
        return plan;
    }
    const int64_t chunks = divUp(tiling->total, tiles);
    if(chunks > WINOGRAD_ND_MAX_CHUNKS)
    {
        say(why,
            "more than " + std::to_string(WINOGRAD_ND_MAX_CHUNKS)
                + " chunks (a larger chunk serves the problem)");
        return plan;
    }
    // The kernel numbers a chunk's tiles from r0 in i32 (r0 < perImage).
    if(tiling->perImage > INT_LIMIT - tiles || problem.n > INT_LIMIT)
    {
        say(why, "tiles of an image past 32 bits");
        return plan;
    }
    plan.workspace = {{"u", *uBytes},
                      {"v", problem.c * POSITIONS * tiles * 4},
                      {"m", problem.k * POSITIONS * tiles * 4}};
    plan.launches.push_back(ndLaunch("filter", "filter", 0, tiles, tiling->perImage));
    for(int64_t first = 0; first < tiling->total; first += tiles)
    {
        const int64_t count = std::min(tiles, tiling->total - first);
        const std::string at = std::to_string(first);
        plan.launches.push_back(ndLaunch("input@" + at, "input", first, count, tiling->perImage));
        plan.launches.push_back(ndLaunch("gemm@" + at, "main", first, count, tiling->perImage));
        plan.launches.push_back(ndLaunch("output@" + at, "output", first, count, tiling->perImage));
        // Each chunk's output launch writes final y values for its own tiles (absolute image and
        // output coordinates), so a fused epilogue runs on every one.
        plan.epilogueLaunches.emplace_back(plan.launches.size() - 1);
    }
    return plan;
}

namespace
{

struct WinogradNdFwd
{
    static constexpr std::string_view ENGINE = "jitkc:conv_winograd_nd_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_winograd_nd_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
    /// A fused pointwise chain on the f32 outputs of every chunk's output launch, at the kernel's
    /// hook "y" on (n, k, z, p, q), i64 (the shared default).
    static constexpr bool FUSION = true;

    static std::string admits(const ConvProblem& problem, const MatchContext& context)
    {
        return winogradNdAdmits(problem, context.deviceProperties.gcnArchName);
    }

    /// The original's declared order: gemm_bm 64 before 128, chunk 256 before 4096 within each.
    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& kernel)
    {
        const auto config = winogradNdConfigOf(kernel);
        if(!config.has_value())
        {
            return -1.0;
        }
        return 1.0 + (config->gemmBm == 64 ? 2.0 : 0.0) + (config->chunk == 256 ? 1.0 : 0.0);
    }

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& /*context*/,
                         const KernelDefinition& kernel)
    {
        std::string why;
        const auto config = winogradNdConfigOf(kernel);
        ConvPlan plan;
        if(!config.has_value())
        {
            why = "unknown config metadata";
        }
        else
        {
            plan = winogradNdPlan(problem, *config, WINOGRAD_ND_WORKSPACE_LIMIT, &why);
        }
        if(plan.launches.empty())
        {
            HIPDNN_PLUGIN_LOG_INFO(ENGINE << " declined " << kernel.name << ": " << why);
        }
        return plan;
    }
};

} // namespace

std::vector<EngineEntry> enginesOfWinogradNd()
{
    return {engineEntry<WinogradNdFwd>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
