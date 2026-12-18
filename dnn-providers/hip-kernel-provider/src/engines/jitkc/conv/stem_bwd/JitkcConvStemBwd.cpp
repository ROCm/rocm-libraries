// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/stem_bwd/JitkcConvStemBwd.hpp"

/**
 * @file JitkcConvStemBwd.cpp
 * @brief jitkc:conv_stem_bwd: backward data for at most 4 input channels by stride-phase
 *        super-pixels (src/engines/jitkc/conv/stem_bwd/kernels/conv_stem_bwd). Two launches:
 *        conv_stem_bwd_transform rearranges the filter into the workspace, then the UKD's kernel.
 *        The transform's runtime values mirror the main descriptor's lets (kp, kpr, woh, wow,
 *        sdh, sdw); the host test checks the mirror against them.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace stem_bwd
{

namespace
{

/// floor(a / b), b > 0.
int64_t floorDiv(int64_t a, int64_t b)
{
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

int64_t ceilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

} // namespace

std::optional<Geometry> geometryNamed(std::string_view name)
{
    static constexpr std::array<std::pair<std::string_view, Geometry>, 16> S_GEOMS{{
        {"s2u4", {2, 4, 0, 0}},
        {"s2u2", {2, 2, 0, 0}},
        {"s2u3", {2, 3, 0, 0}},
        {"s2u1", {2, 1, 0, 0}},
        {"s1u3", {1, 3, 0, 0}},
        {"s1u5", {1, 5, 0, 0}},
        {"s1u7", {1, 7, 0, 0}},
        {"s1u1", {1, 1, 0, 0}},
        {"s4u1", {4, 1, 0, 0}},
        {"s4u4", {4, 4, 0, 0}},
        {"s2u4t1", {2, 4, 1, 0}},
        {"s2u4t3", {2, 4, 3, 0}},
        {"s1u3t3", {1, 3, 3, 0}},
        {"sd2u2", {1, 2, 0, 2}},
        {"sd2u3", {1, 3, 0, 2}},
        {"sd2u4", {1, 4, 0, 2}},
    }};
    for(const auto& [geomName, geometry] : S_GEOMS)
    {
        if(geomName == name)
        {
            return geometry;
        }
    }
    return std::nullopt;
}

std::optional<TransformPlan>
    transformPlanOf(const ConvProblem& problem,
                    const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel)
{
    try
    {
        const auto geometry = geometryNamed(kernel.getStringMetadata("geom"));
        if(!geometry.has_value())
        {
            return std::nullopt;
        }
        const int64_t layout = kernel.getIntMetadata("layout");
        const int64_t vec = kernel.getIntMetadata("vec");
        const int64_t kc = kernel.getIntMetadata("kc");
        TransformPlan t;
        t.nb = kernel.getIntMetadata("nb");
        t.kc = kc;
        t.u = geometry->window;
        t.ft = geometry->taps;
        t.sd = geometry->spaceToDepth;
        t.phases = t.sd != 0 ? t.sd : geometry->stride;
        t.sdv = t.sd != 0 && layout == 0 && vec > 1 ? 1 : 0;
        const int64_t chunk = t.sdv != 0 ? kc / t.sd : kc;
        t.kpr = ceilDiv(problem.k, chunk) * chunk;
        if(t.sdv != 0)
        {
            t.kp = t.sd * ceilDiv(problem.k, chunk) * kc;
        }
        else
        {
            t.kp = t.kpr * std::max<int64_t>(t.ft, 1) * (t.sd != 0 ? t.sd * t.sd : 1);
        }
        const auto window = [&](int64_t pad, int64_t filter, int64_t& offset, int64_t& shift) {
            if(t.sd != 0)
            {
                const int64_t lo = pad - filter + 1;
                shift = lo - 2 * floorDiv(lo, 2);
                offset = (pad + 1 - shift) / 2;
            }
            else
            {
                shift = 0;
                offset = (geometry->stride - 1 + pad) / geometry->stride;
            }
        };
        window(problem.prePadding.at(1), problem.filter.at(1), t.oh, t.dh);
        window(problem.prePadding.at(2), problem.filter.at(2), t.ow, t.dw);
        t.elementBytes = kernel.getStringMetadata("dtype") == "f32" ? 4 : 2;
        t.bytes = t.nb * t.u * t.u * t.kp * t.elementBytes;
        return t;
    }
    catch(const std::exception&)
    {
        return std::nullopt;
    }
}

} // namespace stem_bwd

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;

/// The filter transform: the engine's auxiliary kernel (its descriptor's hipdnn.auxiliaries).
constexpr std::string_view TRANSFORM_AUXILIARY = "conv_stem_bwd_transform";

struct StemBwd
{
    static constexpr std::string_view ENGINE = "jitkc:conv_stem_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_stem_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;

    /// The descriptor states every gate (channels, layouts, window, depth, limits).
    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        return problem.groups == 1 ? std::string() : std::string("groups other than 1");
    }

    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& /*context*/,
                         const KernelDefinition& kernel)
    {
        ConvPlan plan;
        const auto t = stem_bwd::transformPlanOf(problem, kernel);
        if(!t.has_value())
        {
            return plan;
        }
        plan.workspace = {{"b", t->bytes}};
        ConvLaunch pre;
        pre.label = "transform";
        pre.auxiliary = std::string(TRANSFORM_AUXILIARY);
        pre.knobs = {{"dtype", std::string(jitkcDataTypeName(problem.dataType))}};
        pre.pointers = {{"w", ConvOperand::W, {}}, {"b", ConvOperand::W, "b"}};
        pre.ints = {{"sb_nb", t->nb},
                    {"sb_u", t->u},
                    {"sb_kp", t->kp},
                    {"sb_kpr", t->kpr},
                    {"sb_oh", t->oh},
                    {"sb_ow", t->ow},
                    {"sb_phh", t->phases},
                    {"sb_phw", t->phases},
                    {"sb_ft", t->ft},
                    {"sb_sd", t->sd},
                    {"sb_kc", t->kc},
                    {"sb_sdv", t->sdv},
                    {"sb_dh", t->dh},
                    {"sb_dw", t->dw}};
        ConvLaunch conv;
        conv.label = "main";
        // The filter itself too: a block with a non-finite dy or tap recomputes its outputs from it.
        conv.pointers = {{"dy", ConvOperand::Y, {}},
                         {"b", ConvOperand::W, "b"},
                         {"w", ConvOperand::W, {}},
                         {"dx", ConvOperand::X, {}}};
        plan.launches = {pre, conv};
        return plan;
    }
};

} // namespace

std::vector<EngineEntry> enginesOfStemBwd()
{
    return {engineEntry<StemBwd>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
