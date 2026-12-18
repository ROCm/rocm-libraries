// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>
#include <hipdnn_plugin_sdk/ingestor/MatchContext.hpp>

#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogue.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/smallc/JitkcConvSmallc.hpp"

/**
 * @file JitkcConvSmallc.cpp
 * @brief jitkc:conv_smallc_fwd and jitkc:conv_smallc_bwd: the small-input-channel convolution
 *        (src/engines/jitkc/conv/conv_smallc_{fwd,bwd}, shared module smallc/core.lua). Two launches:
 *        conv_smallc_format writes the formatted weights into the workspace, then the UKD's
 *        kernel runs the convolution from them. Each config bakes its filter geometry and channel
 *        bound; the descriptor's applicability matches them to the graph. Every config is admitted
 *        on correctness alone and ranked by autotune.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace smallc
{

int64_t pow2Ceil(int64_t value)
{
    int64_t p = 1;
    while(p < value)
    {
        p *= 2;
    }
    return p;
}

int64_t reductionStep(std::string_view atom, std::string_view dtype, std::string_view arch)
{
    if(atom == "fma")
    {
        return 1;
    }
    if(atom == "mfma_x32")
    {
        return 32;
    }
    if(atom == "wmma")
    {
        return 16;
    }
    if(atom == "wmma125")
    {
        return dtype == "f32" ? 4 : 32; // gfx1250: 16x16x32, exact-fp32 16x16x4
    }
    if(dtype == "bf16" && hipdnn_plugin_sdk::stripArchFeatures(arch) == "gfx908")
    {
        return 8; // gfx908 has no bf16 16x16x16 (.1k) MFMA: 16x16x8
    }
    return dtype == "f32" ? 4 : 16;
}

std::optional<FormatPlan> formatPlanOf(const ConvProblem& problem,
                                       const hipdnn_plugin_sdk::ingestor::KernelDefinition& kernel,
                                       std::string_view arch)
{
    try
    {
        const auto atom = kernel.getStringMetadata("atom");
        const auto dtype = kernel.getStringMetadata("dtype");
        const int64_t kd = kernel.getIntMetadata("kd");
        const int64_t r = kernel.getIntMetadata("r");
        const int64_t cmax = kernel.getIntMetadata("cmax");
        const int64_t fn = kernel.getIntMetadata("fn");
        const int64_t wn = kernel.getIntMetadata("wn");
        const bool fma = atom == "fma";
        const bool backward = problem.direction == ConvDirection::BACKWARD_DATA;
        FormatPlan plan;
        const int64_t step = reductionStep(atom, dtype, arch);
        plan.sp = pow2Ceil(r);
        plan.kpl = (cmax * kd * r * plan.sp + step - 1) / step * step;
        plan.blockColumns = fma ? wn * 16 : wn * fn * 16;
        const int64_t outputChannels = backward ? problem.c : problem.k;
        plan.kpad
            = (outputChannels + plan.blockColumns - 1) / plan.blockColumns * plan.blockColumns;
        plan.elementBytes = dtype == "f32" ? 4 : 2;
        plan.fma = fma;
        return plan;
    }
    catch(const std::exception&)
    {
        return std::nullopt;
    }
}

} // namespace smallc

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;

constexpr int64_t INT32_LIMIT = 2147483647;

using hipdnn_plugin_sdk::ingestor::MatchContext;

/// The weight pre-pass: the engines' auxiliary kernel (their descriptors' hipdnn.auxiliaries).
constexpr std::string_view FORMAT_AUXILIARY = "conv_smallc_format";

/// What both engines share: the two-launch plan and the gates the descriptor cannot state.
struct SmallcCommon
{
    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        if(problem.groups != 1)
        {
            return "groups other than 1";
        }

        if(problem.direction == ConvDirection::BACKWARD_DATA)
        {
            for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
            {
                if(problem.stride.at(axis) != 1)
                {
                    return "backward data at a stride other than 1";
                }
            }
        }
        return {};
    }

    /// Every admitted config is a candidate; autotune ranks them.
    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        ConvPlan plan;
        const auto format
            = smallc::formatPlanOf(problem, kernel, context.deviceProperties.gcnArchName);
        if(!format.has_value())
        {
            return plan; // no launch: checkPlan declines the UKD
        }
        const bool backward = problem.direction == ConvDirection::BACKWARD_DATA;
        plan.workspace = {{"wf", format->kpad * format->kpl * format->elementBytes}};

        ConvLaunch pre;
        pre.label = "format";
        pre.auxiliary = std::string(FORMAT_AUXILIARY);
        pre.knobs = {{"dtype", std::string(jitkcDataTypeName(problem.dataType))}};
        pre.pointers = {{"w", ConvOperand::W, {}}, {"wf", ConvOperand::W, "wf"}};
        // The filter in the main kernel's roles: backward data swaps k and c (the transpose);
        // it is reflected for convolution mode, and once more for backward data.
        const auto& ws = problem.wStrides;
        pre.ints = {{"fk", backward ? problem.c : problem.k},
                    {"fc", backward ? problem.k : problem.c},
                    {"f_sn", backward ? ws.at(1) : ws.at(0)},
                    {"f_sc", backward ? ws.at(0) : ws.at(1)},
                    {"f_st", ws.at(2)},
                    {"f_sr", ws.at(3)},
                    {"f_ss", ws.at(4)},
                    {"sp", format->sp},
                    {"kpl", format->kpl},
                    {"kpad", format->kpad},
                    {"flipf", problem.flipFilter != backward ? 1 : 0},
                    {"bn", format->fma ? format->blockColumns : 0}};

        ConvLaunch conv;
        conv.label = "main";
        if(backward)
        {
            conv.pointers = {{"dy", ConvOperand::Y, {}},
                             {"wf", ConvOperand::W, "wf"},
                             {"dx", ConvOperand::X, {}}};
        }
        else
        {
            conv.pointers = {
                {"x", ConvOperand::X, {}}, {"wf", ConvOperand::W, "wf"}, {"y", ConvOperand::Y, {}}};
        }
        plan.launches = {pre, conv};
        return plan;
    }
};

struct SmallcFwd : SmallcCommon
{
    /// The kernel applies a fused pointwise chain at every store (hook "y") on 32-bit
    /// coordinates, so per-element operand strides are i32: admits() declines an operand read
    /// past 2^31 elements.
    static constexpr bool FUSION = true;
    static inline const EpilogueHook EPILOGUE_HOOK{"y", {"n", "k", "z", "p", "q"}, "i32"};

    static std::string admits(const ConvProblem& problem, const MatchContext& context)
    {
        for(const auto& operand : problem.epilogue.operands)
        {
            if(operand.largestOffset > INT32_LIMIT)
            {
                return "an epilogue operand is read past 2^31 elements (32-bit hook)";
            }
        }
        return SmallcCommon::admits(problem, context);
    }

    static constexpr std::string_view ENGINE = "jitkc:conv_smallc_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_smallc_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
};

/// Unit-stride backward data into few dy channels, as the forward convolution over dy.
struct SmallcBwd : SmallcCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_smallc_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_smallc_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

} // namespace

std::vector<EngineEntry> enginesOfSmallc()
{
    return {engineEntry<SmallcFwd>(), engineEntry<SmallcBwd>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
