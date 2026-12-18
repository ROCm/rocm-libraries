// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogue.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/group_valu/JitkcConvGroupValu.hpp"

/**
 * @file JitkcConvGroupValu.cpp
 * @brief jitkc:conv_group_valu_{fwd,bwd}: grouped convolution forward and backward data on vector
 *        ALU, lanes along the output row (src/engines/jitkc/conv/group_valu/kernels/conv_group_valu, a port of the hip
 *        kernel provider's CONV_GROUP_VALU_FWD / _BWD). Two launches of one descriptor: the
 *        `prepare` stage writes the fp32 filter into the workspace region `wt`, the `main` stage
 *        convolves. The planner derives per problem what the HIP original compiled per problem:
 *        load and store widths, the ragged-width variants, height/depth upsampling, rows a
 *        workgroup.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{
namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
using hipdnn_plugin_sdk::ingestor::MetadataValues;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

constexpr int64_t INT_LIMIT = std::numeric_limits<int32_t>::max();
/// Byte offsets within the images one pass spans stay below 2^31 (32-bit offsets and their
/// out-of-range marker 2^31).
constexpr int64_t OFFSET_LIMIT = int64_t{1} << 31;
constexpr int64_t GRID_Y_LIMIT = 65535;
/// Row blocks aim at this many workgroups a compute unit.
constexpr int64_t WORKGROUPS_PER_UNIT = 4;
constexpr int64_t FALLBACK_UNITS = 64;

/// A catalog UKD's config (its metadata).
struct Tile
{
    std::string layout;
    int64_t kb = 0;
    int64_t cb = 0;
    int64_t p = 0;
    int64_t nw = 0;
    int64_t fd = 0;
    int64_t fr = 0;
    int64_t fs = 0;
    int64_t sw = 0;
    int64_t dw = 0;
    int64_t pw = 0;
};

std::optional<Tile> tileOf(const KernelDefinition& kernel)
{
    Tile tile;
    try
    {
        tile.layout = kernel.getStringMetadata("layout");
        tile.kb = kernel.getIntMetadata("kb");
        tile.cb = kernel.getIntMetadata("cb");
        tile.p = kernel.getIntMetadata("p");
        tile.nw = kernel.getIntMetadata("nw");
        tile.fd = kernel.getIntMetadata("fd");
        tile.fr = kernel.getIntMetadata("fr");
        tile.fs = kernel.getIntMetadata("fs");
        tile.sw = kernel.getIntMetadata("sw");
        tile.dw = kernel.getIntMetadata("dw");
        tile.pw = kernel.getIntMetadata("pw");
    }
    catch(const std::exception&)
    {
        return std::nullopt;
    }
    if((tile.layout != "nchw" && tile.layout != "nhwc") || tile.kb < 1 || tile.cb < 1 || tile.p < 1
       || tile.nw < 1 || tile.sw < 1 || tile.dw < 1 || tile.pw < 0)
    {
        return std::nullopt;
    }
    return tile;
}

/// The shipped arch split (the hip kernel provider's two packs): the `valu` tiles serve gfx906
/// and gfx908, the few `mma` tiles every other arch. A sweep-winner rule kept as shipped,
/// pending a user decision; the kernel itself runs every tile on every arch.
bool isMmaTile(const Tile& t)
{
    const bool f3 = t.fd == 1 && t.sw == 1;
    if(t.cb != 2 || t.nw != 2)
    {
        return false;
    }
    return f3 ? (t.kb == 4 && t.p == 8) || (t.kb == 8 && t.p == 4) : t.kb == 4 && t.p == 4;
}

bool valuArch(std::string_view gcnArchName)
{
    const auto arch = hipdnn_plugin_sdk::stripArchFeatures(gcnArchName);
    return arch == "gfx906" || arch == "gfx908";
}

int waveOf(const MatchContext& context)
{
    const int reported = context.deviceProperties.warpSize;
    if(reported == 32 || reported == 64)
    {
        return reported;
    }
    const auto arch = hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName);
    return arch.size() >= 5 && arch.substr(0, 4) == "gfx1" ? 32 : 64;
}

/// The byte alignment the graph declares for tensor @p uid's pointer, at most 16; 0 if missing.
int pointerAlignment(const MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto found = tensors.find(uid);
    if(found == tensors.end() || found->second == nullptr)
    {
        return 0;
    }
    const int64_t declared = found->second->alignment();
    int align = 16;
    while(align > 1 && declared % align != 0)
    {
        align /= 2;
    }
    return align;
}

/// The widest access (16, 8 or 4 bytes) every run, stride and the pointer allow, as the kernel's
/// `vbx` / `vby` knob: 0 for one element.
int64_t accessKnob(int64_t runBytes,
                   std::initializer_list<int64_t> strideBytes,
                   int pointerAlign,
                   int64_t elementBytes)
{
    for(int64_t vb = 16; vb > elementBytes; vb /= 2)
    {
        bool ok = runBytes % vb == 0 && pointerAlign % vb == 0;
        for(const int64_t s : strideBytes)
        {
            ok = ok && s % vb == 0;
        }
        if(ok)
        {
            return vb == 4 && elementBytes == 4 ? 0 : vb;
        }
    }
    return 0;
}

int64_t divUp(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

bool fitsInt(int64_t value)
{
    return value >= 0 && value <= INT_LIMIT;
}

} // namespace

std::optional<GroupValuPlan> planGroupValu(const ConvProblem& problem,
                                           const MatchContext& context,
                                           const KernelDefinition& kernel,
                                           std::string& why)
{
    const bool bwd = problem.direction == ConvDirection::BACKWARD_DATA;
    const auto tile = tileOf(kernel);
    if(!tile.has_value())
    {
        why = "malformed config";
        return std::nullopt;
    }
    const auto& t = *tile;
    if(isMmaTile(t) == valuArch(context.deviceProperties.gcnArchName))
    {
        why = "the tile does not ship for this arch";
        return std::nullopt;
    }
    // Every runtime value is an i32 kernel argument.
    for(const int64_t v : {problem.n, problem.c, problem.k, problem.groups})
    {
        if(!fitsInt(v))
        {
            why = "an extent past 32 bits";
            return std::nullopt;
        }
    }
    for(size_t a = 0; a < SPATIAL_DIMS; ++a)
    {
        for(const int64_t v : {problem.in.at(a),
                               problem.out.at(a),
                               problem.filter.at(a),
                               problem.prePadding.at(a),
                               problem.stride.at(a),
                               problem.dilation.at(a)})
        {
            if(!fitsInt(v))
            {
                why = "a geometry value past 32 bits";
                return std::nullopt;
            }
        }
    }
    for(size_t a = 0; a < TENSOR_DIMS; ++a)
    {
        if(!fitsInt(problem.xStrides.at(a)) || !fitsInt(problem.wStrides.at(a))
           || !fitsInt(problem.yStrides.at(a)))
        {
            why = "a tensor stride past 32 bits";
            return std::nullopt;
        }
    }
    // The filter class.
    if(problem.filter[0] != t.fd || problem.filter[1] != t.fr || problem.filter[2] != t.fs
       || problem.stride[2] != t.sw || problem.dilation[2] != t.dw || problem.prePadding[2] != t.pw)
    {
        why = "the filter class differs";
        return std::nullopt;
    }
    // The lane axis is packed in x and y.
    const bool nchw = t.layout == "nchw";
    if(nchw ? problem.xStrides[4] != 1 || problem.yStrides[4] != 1
            : problem.xStrides[1] != 1 || problem.yStrides[1] != 1)
    {
        why = "the layout differs";
        return std::nullopt;
    }
    const int wave = waveOf(context);
    // Kernel roles.
    const int64_t cpg = problem.c / problem.groups;
    const int64_t kpg = problem.k / problem.groups;
    const int64_t ci = bwd ? kpg : cpg;
    const int64_t ko = bwd ? cpg : kpg;
    if(ko % t.kb != 0 || ci % t.cb != 0)
    {
        why = "the tile does not divide the channels a group";
        return std::nullopt;
    }
    const auto& kin = bwd ? problem.out : problem.in;
    const auto& kout = bwd ? problem.in : problem.out;
    if(bwd
       && ((t.fd - 1) * problem.dilation[0] < problem.prePadding[0]
           || (t.fr - 1) * problem.dilation[1] < problem.prePadding[1]))
    {
        why = "padding past the filter span";
        return std::nullopt;
    }
    const int64_t own = bwd ? t.p / t.sw : t.p * t.sw;
    const int64_t need = std::max(divUp(kin[2], own), divUp(kout[2], t.p));
    int64_t lanes = 1;
    while(lanes < need)
    {
        lanes *= 2;
    }
    if(lanes > wave)
    {
        why = "the row does not fit a wave";
        return std::nullopt;
    }
    const int64_t rowsPerPass = wave / lanes;
    const int64_t rowsAnImage = kout[0] * kout[1];
    const int64_t rows = problem.n * rowsAnImage;
    if(rows > INT_LIMIT)
    {
        why = "rows past 32 bits";
        return std::nullopt;
    }
    const auto& inStr = bwd ? problem.yStrides : problem.xStrides;
    const auto& outStr = bwd ? problem.xStrides : problem.yStrides;
    const int64_t es = problem.dataType == data_objects::DataType::FLOAT ? 4 : 2;
    // Offsets within the images one pass spans stay within 31 bits (every value below fits
    // 32 bits, so the sums fit 64).
    const int64_t images = std::min<int64_t>(problem.n, divUp(rowsPerPass - 1, rowsAnImage) + 1);
    const auto reach = [&](const Strides& str, int64_t channels, const Spatial& ext, int64_t w) {
        return (images * str[0] + channels * str[1] + ext[0] * str[2] + ext[1] * str[3]
                + w * str[4])
               * es;
    };
    if(reach(inStr, ci, kin, lanes * own + own) >= OFFSET_LIMIT
       || reach(outStr, ko, kout, lanes * t.p + t.p) >= OFFSET_LIMIT)
    {
        why = "a pass reaches past 2^31 bytes";
        return std::nullopt;
    }
    const int inAlign = pointerAlignment(context, bwd ? problem.operands.y : problem.operands.x);
    const int outAlign = pointerAlignment(context, bwd ? problem.operands.x : problem.operands.y);
    if(inAlign < es || outAlign < es)
    {
        why = "a pointer below its element alignment";
        return std::nullopt;
    }
    const int64_t blocksY = problem.groups * (ko / t.kb);
    const int64_t prepared = problem.groups * ko * ci * t.fd * t.fr * t.fs;
    if(blocksY > GRID_Y_LIMIT || prepared > INT_LIMIT)
    {
        why = "a grid past its limit";
        return std::nullopt;
    }

    const bool ragged = nchw && (kin[2] % own != 0 || kout[2] % t.p != 0);
    const bool colmask = nchw && kout[2] % t.p != 0;
    int64_t vbx = 0;
    int64_t vby = 0;
    if(nchw)
    {
        vbx = ragged ? 0
                     : accessKnob(own * es,
                                  {inStr[0] * es, inStr[1] * es, inStr[2] * es, inStr[3] * es},
                                  inAlign,
                                  es);
        vby = colmask ? 0
                      : accessKnob(t.p * es,
                                   {outStr[0] * es, outStr[1] * es, outStr[2] * es, outStr[3] * es},
                                   outAlign,
                                   es);
    }
    else
    {
        vbx = accessKnob(t.cb * es,
                         {inStr[0] * es, inStr[2] * es, inStr[3] * es, inStr[4] * es, ci * es},
                         inAlign,
                         es);
        vby = accessKnob(t.kb * es,
                         {outStr[0] * es, outStr[2] * es, outStr[3] * es, outStr[4] * es, ko * es},
                         outAlign,
                         es);
    }

    GroupValuPlan plan;
    // Overlays on the UKD's own knob vector: only what the problem derives (a UKD's metadata also
    // carries fields that are no knobs, e.g. jitkc_*, which an overlay may not name).
    plan.mainKnobs["stage"] = std::string("main");
    plan.mainKnobs["vbx"] = vbx;
    plan.mainKnobs["vby"] = vby;
    plan.mainKnobs["ragged"] = ragged;
    plan.mainKnobs["colmask"] = colmask;
    // The prepare stage of the same UKD (its vector with the stage overlaid).
    plan.prepareKnobs = {{"stage", std::string("prepare")}};
    // Row blocks: about four workgroups a compute unit, each wave at least one pass.
    const int64_t reported = device_units::computeUnits(context.deviceProperties);
    const int64_t units = reported > 0 ? reported : FALLBACK_UNITS;
    const int64_t perBlock = t.nw * rowsPerPass;
    const int64_t rowBlocks = std::clamp<int64_t>(divUp(WORKGROUPS_PER_UNIT * units, blocksY),
                                                  1,
                                                  std::max<int64_t>(1, divUp(rows, perBlock)));
    plan.rowsPerBlock = divUp(divUp(rows, rowBlocks), rowsPerPass) * rowsPerPass;
    plan.preparedBytes = prepared * static_cast<int64_t>(sizeof(float));
    return plan;
}

namespace
{

/// Both launches bind every pointer param: x, w, y in forward roles (backward data reads dy from
/// y and writes dx to x), wt and wt_out to the prepared filter.
std::vector<PointerBinding> groupValuPointers()
{
    return {PointerBinding{"x", ConvOperand::X, {}},
            PointerBinding{"w", ConvOperand::W, {}},
            PointerBinding{"y", ConvOperand::Y, {}},
            PointerBinding{"wt", ConvOperand::X, "wt"},
            PointerBinding{"wt_out", ConvOperand::X, "wt"}};
}

/// What the forward and backward-data engines share.
template <typename Self>
struct GroupValuCommon
{
    static std::string admits(const ConvProblem& /*problem*/, const MatchContext& context)
    {
        // f32 sums: a compute type of f32 (or none) only, as the original.
        const auto compute = context.graph.getNodeWrapper(0).computeDataType();
        if(compute != data_objects::DataType::UNSET && compute != data_objects::DataType::FLOAT)
        {
            return "compute type other than FLOAT";
        }
        return {};
    }

    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }

    /// prepare (the fp32 filter into `wt`), then main. A UKD that does not serve the problem has
    /// no launch, which declines it at kernel match.
    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        std::string why;
        const auto gv = planGroupValu(problem, context, kernel, why);
        if(!gv.has_value())
        {
            HIPDNN_PLUGIN_LOG_INFO(Self::ENGINE << " declined " << kernel.name << ": " << why);
            return ConvPlan{};
        }
        const std::vector<std::pair<std::string, int64_t>> ints{
            {"rows_per_block", gv->rowsPerBlock}};
        // Both launches are the UKD's own descriptor with their own knob vectors (the prepare stage, then
        // the main stage with the planner-derived knobs).
        // (An empty `auxiliary` with knobs overlays them on the UKD's vector.)
        ConvPlan plan;
        plan.workspace = {WorkspaceRegion{"wt", gv->preparedBytes}};
        plan.launches = {ConvLaunch{"prepare", {}, gv->prepareKnobs, groupValuPointers(), ints, {}},
                         ConvLaunch{"main", {}, gv->mainKnobs, groupValuPointers(), ints, {}}};
        return plan;
    }

private:
    GroupValuCommon() = default;
    friend Self;
};

/// Forward takes a fused pointwise epilogue: the main kernel's hook "y" on (n, k, z, p, q) indexes
/// in 32 bits, so a per-element operand read past 2^31 elements is declined.
struct GroupValuFwd : GroupValuCommon<GroupValuFwd>
{
    static constexpr bool FUSION = true;
    static inline const EpilogueHook EPILOGUE_HOOK{"y", {"n", "k", "z", "p", "q"}, "i32"};

    static std::string admits(const ConvProblem& problem, const MatchContext& context)
    {
        for(const auto& operand : problem.epilogue.operands)
        {
            if(operand.largestOffset > INT_LIMIT)
            {
                return "an epilogue operand past 2^31 elements";
            }
        }
        return GroupValuCommon<GroupValuFwd>::admits(problem, context);
    }

    static constexpr std::string_view ENGINE = "jitkc:conv_group_valu_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_group_valu_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
};

struct GroupValuBwd : GroupValuCommon<GroupValuBwd>
{
    static constexpr std::string_view ENGINE = "jitkc:conv_group_valu_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_group_valu_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

} // namespace

std::vector<EngineEntry> enginesOfGroupValu()
{
    return {engineEntry<GroupValuFwd>(), engineEntry<GroupValuBwd>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
