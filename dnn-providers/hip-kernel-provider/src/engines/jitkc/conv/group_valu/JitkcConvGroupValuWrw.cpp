// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/common/JitkcConvSplitReduce.hpp"
#include "engines/jitkc/conv/group_valu/JitkcConvGroupValuWrw.hpp"

/**
 * @file JitkcConvGroupValuWrw.cpp
 * @brief jitkc:conv_group_valu_wrw: grouped convolution backward weights on vector ALU
 *        (src/engines/jitkc/conv/group_valu/kernels/conv_group_valu_wrw, a port of the hip kernel provider's
 *        CONV_GROUP_VALU_WRW). The planner derives what the HIP original compiled per problem (load
 *        widths, ragged variants, 3-D, the ring walk) and the splits: one split writes dw
 *        directly; several write f32 partials (packed [K][C/G][T][R][S] slabs in the workspace,
 *        the filter already reflected) which the shared fixed-order reduce
 *        (conv_common/conv_split_reduce, an auxiliary) adds in split order into dw.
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
constexpr int64_t OFFSET_LIMIT = int64_t{1} << 31;
constexpr int64_t GRID_Y_LIMIT = 65535;
constexpr int64_t FALLBACK_UNITS = 64;
/// The f32 partials of all splits (splits x the dw elements) stay within this many bytes; the
/// planner halves the splits until they do (the HIP original's cap).
constexpr int64_t PARTIALS_CAP_BYTES = int64_t{256} << 20;
/// Reserved plans are split into whole rounds only below this many rows a wave unsplit.
constexpr int64_t WHOLE_ROUNDS_MAX_ROWS = 128;

struct WrwTile
{
    std::string layout;
    int64_t cb = 0, kb = 0, p = 0, nw = 0, fr = 0, fs = 0, sw = 0, dw = 0, pw = 0;
    bool ring = false;
    bool dot2 = false;
};

std::optional<WrwTile> wrwTileOf(const KernelDefinition& kernel)
{
    WrwTile t;
    try
    {
        t.layout = kernel.getStringMetadata("layout");
        t.cb = kernel.getIntMetadata("cb");
        t.kb = kernel.getIntMetadata("kb");
        t.p = kernel.getIntMetadata("p");
        t.nw = kernel.getIntMetadata("nw");
        t.fr = kernel.getIntMetadata("fr");
        t.fs = kernel.getIntMetadata("fs");
        t.sw = kernel.getIntMetadata("sw");
        t.dw = kernel.getIntMetadata("dw");
        t.pw = kernel.getIntMetadata("pw");
        const auto boolOf = [&kernel](const char* name) {
            const auto v = kernel.tryGetMetadata(name);
            if(!v.has_value())
            {
                return false;
            }
            if(const auto* b = std::get_if<bool>(&*v))
            {
                return *b;
            }
            const auto* i = std::get_if<int64_t>(&*v);
            return i != nullptr && *i != 0;
        };
        t.ring = boolOf("ring");
        t.dot2 = boolOf("dot2");
    }
    catch(const std::exception&)
    {
        return std::nullopt;
    }
    if((t.layout != "nchw" && t.layout != "nhwc") || t.cb < 1 || t.kb < 1 || t.p < 1 || t.nw < 1
       || t.sw < 1)
    {
        return std::nullopt;
    }
    return t;
}

/// The shipped arch split: the `valu` pack's tiles serve gfx906 / gfx908, the `mma` pack's the
/// other arches, the depthwise tiles (cb = kb = 1) every arch. A sweep-winner rule kept as
/// shipped, pending a user decision.
bool shipsOn(const WrwTile& t, std::string_view gcnArchName)
{
    if(t.cb == 1 && t.kb == 1)
    {
        return true;
    }
    const auto arch = hipdnn_plugin_sdk::stripArchFeatures(gcnArchName);
    const bool valuArch = arch == "gfx906" || arch == "gfx908";
    const auto in = [&t](std::initializer_list<std::array<int64_t, 4>> list) {
        return std::any_of(list.begin(), list.end(), [&t](const auto& e) {
            return e[0] == t.cb && e[1] == t.kb && e[2] == t.p && e[3] == t.nw;
        });
    };
    bool mma = false;
    if(t.fr == 3 && t.sw == 1)
    {
        mma = t.ring ? in({{4, 4, 2, 2},
                           {2, 4, 2, 2},
                           {2, 4, 4, 2},
                           {2, 4, 8, 2},
                           {4, 2, 4, 4},
                           {4, 2, 4, 2}})
                     : in({{4, 4, 8, 4}, {1, 4, 8, 2}, {1, 4, 4, 2}, {1, 4, 2, 2}, {1, 8, 4, 2}});
    }
    else if(t.fr == 3)
    {
        mma = in({{2, 4, 4, 2}, {1, 4, 4, 2}});
    }
    else if(t.fr == 1)
    {
        mma = in({{4, 4, 8, 2}, {8, 8, 4, 2}, {8, 8, 8, 2}, {8, 16, 4, 2}});
    }
    else if(t.fr == 5 && !t.ring)
    {
        mma = in({{1, 4, 4, 2}});
    }
    bool valu = false;
    if(t.fr == 3 && t.sw == 1)
    {
        valu = t.ring ? in({{4, 4, 2, 2},
                            {4, 4, 4, 2},
                            {2, 4, 4, 2},
                            {2, 4, 2, 2},
                            {2, 4, 8, 2},
                            {4, 2, 4, 2},
                            {4, 2, 4, 4}})
                      : in({{4, 4, 8, 2},
                            {2, 8, 8, 2},
                            {1, 4, 8, 2},
                            {1, 4, 4, 2},
                            {1, 4, 2, 2},
                            {4, 4, 8, 4},
                            {1, 8, 4, 2},
                            {2, 8, 4, 2},
                            {1, 4, 4, 4},
                            {1, 8, 2, 4},
                            {1, 8, 2, 2}});
    }
    else if(t.fr == 3)
    {
        valu = in(
            {{4, 4, 4, 2}, {2, 4, 4, 2}, {1, 4, 4, 2}, {1, 4, 2, 2}, {1, 8, 2, 4}, {1, 8, 2, 2}});
    }
    else if(t.fr == 1)
    {
        valu = in({{4, 4, 8, 2}, {8, 8, 8, 2}, {8, 8, 4, 2}, {8, 16, 4, 2}});
    }
    else if(t.fr == 5)
    {
        valu = t.ring ? in({{2, 2, 4, 2}}) : in({{1, 4, 4, 2}, {2, 2, 8, 2}});
    }
    return valuArch ? valu : mma;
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

/// The targets whose descriptor `occupancy_pad` can reserve LDS: jitkc's `target.is_cdna` (the
/// gfx9 MFMA family). The wave size and the plan's rows a wave decide the rest.
bool reservesOccupancy(const MatchContext& context)
{
    const auto arch = hipdnn_plugin_sdk::stripArchFeatures(context.deviceProperties.gcnArchName);
    return arch == "gfx908" || arch == "gfx90a" || arch == "gfx942" || arch == "gfx950";
}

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

/// Mirrors the hip kernel provider's ConvGroupValuWrwProblem.cpp planFor, plus the arch split.
std::optional<WrwPlan> planWrw(const ConvProblem& problem,
                               const MatchContext& context,
                               const KernelDefinition& kernel,
                               std::string& why)
{
    const auto tile = wrwTileOf(kernel);
    if(!tile.has_value())
    {
        why = "malformed config";
        return std::nullopt;
    }
    const auto& t = *tile;
    if(!shipsOn(t, context.deviceProperties.gcnArchName))
    {
        why = "the tile does not ship for this arch";
        return std::nullopt;
    }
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
    if(problem.filter[1] != t.fr || problem.filter[2] != t.fs || problem.stride[2] != t.sw
       || problem.dilation[2] != t.dw || problem.prePadding[2] != t.pw)
    {
        why = "the filter class differs";
        return std::nullopt;
    }
    const bool nchw = t.layout == "nchw";
    if(nchw ? problem.xStrides[4] != 1 || problem.yStrides[4] != 1
            : problem.xStrides[1] != 1 || problem.yStrides[1] != 1)
    {
        why = "the layout differs";
        return std::nullopt;
    }
    const int64_t cpg = problem.c / problem.groups;
    const int64_t kpg = problem.k / problem.groups;
    if(cpg % t.cb != 0 || kpg % t.kb != 0)
    {
        why = "the tile does not divide the channels a group";
        return std::nullopt;
    }
    const int wave = waveOf(context);
    const int64_t own = t.p * t.sw;
    const int64_t need = std::max(divUp(problem.in[2], own), divUp(problem.out[2], t.p));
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
    const int64_t rowsAnImage = problem.out[0] * problem.out[1];
    const int64_t rows = problem.n * rowsAnImage;
    if(rows > INT_LIMIT)
    {
        why = "rows past 32 bits";
        return std::nullopt;
    }
    const int64_t es = problem.dataType == data_objects::DataType::FLOAT ? 4 : 2;
    const int64_t images = std::min<int64_t>(problem.n, divUp(rowsPerPass - 1, rowsAnImage) + 1);
    // The bytes a pass reaches past its first image's base, for a pass spanning @p n images.
    const auto passReach = [&](int64_t n) {
        const auto reach
            = [&](const Strides& str, int64_t channels, const Spatial& ext, int64_t w) {
                  return (n * str[0] + channels * str[1] + ext[0] * str[2] + ext[1] * str[3]
                          + w * str[4])
                         * es;
              };
        return std::max(reach(problem.xStrides, t.cb, problem.in, lanes * own + own),
                        reach(problem.yStrides, t.kb, problem.out, lanes * t.p + t.p));
    };
    if(passReach(images) >= OFFSET_LIMIT)
    {
        why = "a pass reaches past 2^31 bytes";
        return std::nullopt;
    }
    const int xAlign = pointerAlignment(context, problem.operands.x);
    const int yAlign = pointerAlignment(context, problem.operands.y);
    if(xAlign < es || yAlign < es)
    {
        why = "a pointer below its element alignment";
        return std::nullopt;
    }
    const bool ragged = nchw && (problem.in[2] % own != 0 || problem.out[2] % t.p != 0);
    const bool colmask = problem.out[2] % t.p != 0;
    const auto& xs = problem.xStrides;
    const auto& ys = problem.yStrides;
    int64_t vbx = 0;
    int64_t vby = 0;
    if(nchw)
    {
        vbx = ragged ? 0
                     : accessKnob(
                           own * es, {xs[0] * es, xs[1] * es, xs[2] * es, xs[3] * es}, xAlign, es);
        vby = ragged ? 0
                     : accessKnob(
                           t.p * es, {ys[0] * es, ys[1] * es, ys[2] * es, ys[3] * es}, yAlign, es);
    }
    else
    {
        vbx = accessKnob(
            t.cb * es, {xs[0] * es, xs[2] * es, xs[3] * es, xs[4] * es, cpg * es}, xAlign, es);
        vby = accessKnob(
            t.kb * es, {ys[0] * es, ys[2] * es, ys[3] * es, ys[4] * es, kpg * es}, yAlign, es);
    }
    if(t.dot2
       && (problem.dataType != data_objects::DataType::HALF || ragged || colmask || vbx < 4
           || vby < 4))
    {
        why = "dot2 needs whole-dword f16 rows";
        return std::nullopt;
    }
    const bool d3 = problem.filter[0] > 1 || problem.in[0] > 1 || problem.out[0] > 1;
    const int64_t tiles = problem.filter[0] * problem.groups * (cpg / t.cb) * (kpg / t.kb);
    if(tiles > INT_LIMIT)
    {
        why = "tiles past 32 bits";
        return std::nullopt;
    }
    const int64_t reported = device_units::computeUnits(context.deviceProperties);
    const int64_t units = reported > 0 ? reported : FALLBACK_UNITS;

    const int64_t elements = problem.k * cpg * problem.filter[0] * t.fr * t.fs;
    // Whole slabs of f32 partials within the cap, and a grid row a split.
    const auto capSplits = [elements](int64_t s) {
        while(s > 1 && s * elements * 4 > PARTIALS_CAP_BYTES)
        {
            s = std::max<int64_t>(1, s / 2);
        }
        return std::min(s, GRID_Y_LIMIT);
    };
    int64_t chunk = 1;
    int64_t itemsPerImage = 1;
    int64_t itemsPerSplit = 1;
    int64_t rowsPerSplit = 1;
    int64_t splits = 1;
    if(t.ring)
    {
        if(problem.stride[1] != 1 || problem.dilation[1] != 1 || d3)
        {
            why = "the ring form needs a 2-D problem at unit height stride and dilation";
            return std::nullopt;
        }
        // Items: about two lane groups a SIMD lane slot, runs of at least 8 rows; a run a
        // multiple of the filter rows (the kernel's unrolled ring steps).
        const int64_t wantGroups = units * 4 * rowsPerPass * 2;
        int64_t perImage = std::max<int64_t>(1, divUp(divUp(wantGroups, tiles), problem.n));
        perImage = std::min<int64_t>(perImage, std::max<int64_t>(1, problem.out[1] / 8));
        chunk = divUp(divUp(problem.out[1], perImage), t.fr) * t.fr;
        itemsPerImage = divUp(problem.out[1], chunk);
        // A ring pass is rowsPerPass items, so it spans images by items, not rows: on wave64 a few
        // items an image make it span several more images than a pass of rows does.
        if(passReach(std::min<int64_t>(problem.n, divUp(rowsPerPass - 1, itemsPerImage) + 1))
           >= OFFSET_LIMIT)
        {
            why = "a ring pass reaches past 2^31 bytes";
            return std::nullopt;
        }
        const int64_t items = problem.n * itemsPerImage;
        if(items > INT_LIMIT)
        {
            why = "items past 32 bits";
            return std::nullopt;
        }
        const int64_t perWorkgroup = t.nw * rowsPerPass;
        splits = std::clamp<int64_t>(
            divUp(2 * units, tiles), 1, std::max<int64_t>(1, divUp(items, perWorkgroup)));
        splits = capSplits(splits);
        itemsPerSplit = divUp(divUp(items, splits), rowsPerPass) * rowsPerPass;
        splits = divUp(items, itemsPerSplit);
    }
    else
    {
        const int64_t rowsPerWorkgroupMin = t.nw * rowsPerPass * 4;
        const int64_t mostSplits = std::max<int64_t>(1, divUp(rows, rowsPerWorkgroupMin));
        splits = std::clamp<int64_t>(divUp(2 * units, tiles), 1, mostSplits);
        splits = capSplits(splits);
        rowsPerSplit = divUp(divUp(rows, splits), rowsPerPass) * rowsPerPass;
        splits = divUp(rows, rowsPerSplit);
        // Reserved plans in whole rounds. Where the descriptor reserves LDS for one wave a SIMD
        // (`occupancy_pad`: wave64 CDNA, channels-last, 8 or more rows a wave), 4 / nw workgroups
        // fit a unit, so a grid a little past a multiple of that runs a last round on a few units
        // (gfx950, a 1x1x1 layer: 576 workgroups against 512 resident, two rounds for 1.125 of
        // work). Take the fewest splits from the planner's whose grid fills its rounds to 90 % on
        // average, keeping 8 or more rows a wave (the reservation) and the partials cap. Only for
        // plans whose waves walk fewer than WHOLE_ROUNDS_MAX_ROWS rows unsplit: on gfx950 the split
        // gained 1.45x / 1.15x at 80 / 32 rows a wave and lost 0.81x / 0.96x at 256 / 240, where the
        // split's workgroups stream other row ranges side by side (DESIGN.md, Planner (WRW)).
        const int64_t unsplitWaveRows = divUp(rowsPerSplit, t.nw * rowsPerPass);
        if(!nchw && wave == 64 && reservesOccupancy(context) && splits == 1
           && unsplitWaveRows < WHOLE_ROUNDS_MAX_ROWS)
        {
            const int64_t resident = units * (4 / t.nw);
            for(int64_t s = splits; s <= mostSplits && capSplits(s) == s; ++s)
            {
                const int64_t perSplit = divUp(divUp(rows, s), rowsPerPass) * rowsPerPass;
                const int64_t actual = divUp(rows, perSplit);
                if(divUp(perSplit, t.nw * rowsPerPass) < 8)
                {
                    break;
                }
                const int64_t grid = tiles * actual;
                if(10 * grid >= 9 * resident * divUp(grid, resident))
                {
                    splits = actual;
                    rowsPerSplit = perSplit;
                    break;
                }
            }
        }
    }

    WrwPlan plan;
    // Overlays on the UKD's own knob vector: only what the problem derives (a UKD's metadata also
    // carries fields that are no knobs, e.g. jitkc_auxiliaries, which an overlay may not name).
    plan.knobs["vbx"] = vbx;
    plan.knobs["vby"] = vby;
    plan.knobs["ragged"] = ragged;
    plan.knobs["colmask"] = colmask;
    plan.knobs["d3"] = d3;
    plan.knobs["split"] = splits > 1;
    // A pass is one output row: the kernel's f32 two-row load lookahead (several rows a pass share
    // filter-row lines, which issued together miss the L1 side by side).
    plan.knobs["onerow"] = rowsPerPass == 1;
    plan.splits = splits;
    plan.elements = elements;
    plan.ints = {{"rows_per_split", std::min(rowsPerSplit, INT_LIMIT)},
                 {"chunk", chunk},
                 {"items_per_image", itemsPerImage},
                 {"items_per_split", itemsPerSplit}};
    return plan;
}

namespace
{

struct GroupValuWrw
{
    static constexpr std::string_view ENGINE = "jitkc:conv_group_valu_wrw";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_group_valu_wrw";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_WEIGHTS;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_WEIGHTS_CONV_ENGINES;

    static std::string admits(const ConvProblem& /*problem*/, const MatchContext& context)
    {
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

    /// The main kernel; with several splits, then the shared reduce.
    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        std::string why;
        const auto wrw = planWrw(problem, context, kernel, why);
        if(!wrw.has_value())
        {
            HIPDNN_PLUGIN_LOG_INFO(ENGINE << " declined " << kernel.name << ": " << why);
            return ConvPlan{};
        }
        ConvPlan plan;
        const bool split = wrw->splits > 1;
        // The main kernel with the planner-derived knobs overlaid on the UKD's; one split writes dw,
        // several their f32 partials (packed [K][C/G][T][R][S] slabs, the filter already reflected).
        ConvLaunch main{"main",
                        {},
                        wrw->knobs,
                        {PointerBinding{"x", ConvOperand::X, {}},
                         PointerBinding{"w", ConvOperand::W, {}},
                         PointerBinding{"y", ConvOperand::Y, {}},
                         split ? PointerBinding{"part", ConvOperand::X, "part"}
                               : PointerBinding{"part", ConvOperand::W, {}}},
                        wrw->ints,
                        {}};
        if(!split)
        {
            plan.launches = {std::move(main)};
            return plan;
        }
        plan.workspace = {WorkspaceRegion{"part", wrw->splits * wrw->elements * 4}};
        // The shared fixed-order reduce adds the splits in order (groups 1, as the HIP fold) and
        // writes dw through its strides, one rounding.
        const auto& ws = problem.wStrides;
        ConvLaunch reduce{
            "reduce",
            "conv_split_reduce",
            {{"otype", kernel.metadata.at("dtype")}, {"groups", int64_t{1}}, {"blend", false}},
            {PointerBinding{"partial", ConvOperand::X, "part"},
             PointerBinding{"y", ConvOperand::W, {}}},
            {{"e0", 1},
             {"e1", problem.k},
             {"e2", problem.c / problem.groups},
             {"e3", problem.filter[0]},
             {"e4", problem.filter[1]},
             {"e5", problem.filter[2]},
             {"slab", wrw->elements},
             {"splits", wrw->splits},
             {"y_s0", 0},
             {"y_s1", ws[0]},
             {"y_s2", ws[1]},
             {"y_s3", ws[2]},
             {"y_s4", ws[3]},
             {"y_s5", ws[4]}},
            {{"alpha", 1.0}, {"beta", 0.0}}};
        // A packed K C/G T R S dw is one run indexed like the partials: rows of the reduce's full
        // lane width (the shared rule) rather than rows of the S filter columns.
        splitReduceFullLaneRows(reduce, false);
        plan.launches = {std::move(main), std::move(reduce)};
        return plan;
    }
};

} // namespace

std::vector<EngineEntry> enginesOfGroupValuWrw()
{
    return {engineEntry<GroupValuWrw>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
