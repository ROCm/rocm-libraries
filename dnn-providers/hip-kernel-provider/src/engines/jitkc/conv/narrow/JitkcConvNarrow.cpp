// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <hipdnn_flatbuffers_sdk/data_objects/data_types_generated.h>

#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"

/**
 * @file JitkcConvNarrow.cpp
 * @brief jitkc:conv_narrow_{fwd,bwd,wrw}: convolutions with at most 8 channels on one side
 *        (src/engines/jitkc/conv/narrow/kernels/conv_narrow, conv_narrow_wrw), a port of the hip kernel provider's
 *        CONV_NARROW_*. Forward and backward data run conv_narrow_prepare (the filter as the products'
 *        B operand, into the workspace) and the UKD's kernel; backward weights runs the UKD's kernel
 *        (fp32 partials into the workspace) and conv_narrow_wrw_reduce. The plan values (strips, bands,
 *        segments, splits) come from the original's planner (ConvNarrowPlan.cpp planFor / planWrw),
 *        and are passed as launch integers. JIT only; ranks after the provider's other conv engines.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;
namespace data_objects = hipdnn_flatbuffers_sdk::data_objects;

constexpr int64_t MAX_NARROW = 8;
constexpr int64_t INT_LIMIT = std::numeric_limits<int>::max();
constexpr int64_t IMAGE_LIMIT = int64_t{1} << 31;
constexpr int64_t PARTIALS_CAP = int64_t{256} << 20;

/// What the planner reads of a matrix atom (descriptor lets ka / kpl): the reduction step and the
/// elements a lane holds; valu: 1, 1.
struct Atom
{
    bool valu = true;
    int64_t ka = 1;
    int64_t kpl = 1;
};

Atom atomOf(const std::string& name)
{
    if(name == "valu")
    {
        return {};
    }
    if(name == "mfma16_f32")
    {
        return {false, 4, 1};
    }
    if(name == "mfma16x32_f16" || name == "mfma16x32_bf16")
    {
        return {false, 32, 8};
    }
    if(name == "wmma11_f16" || name == "wmma11_bf16")
    {
        return {false, 16, 16};
    }
    if(name == "wmma12_f16" || name == "wmma12_bf16")
    {
        return {false, 16, 8};
    }
    if(name == "wmma125_f16" || name == "wmma125_bf16")
    {
        return {false, 32, 16};
    }
    if(name == "wmma125_f32")
    {
        return {false, 4, 2};
    }
    return {false, 16, 4}; // mfma16_f16, mfma16_bf16
}

/// The integers of a knob name in order ("w64r1n4o2p3d0" -> 64 1 4 2 3 0).
std::vector<int64_t> intsOf(const std::string& name)
{
    std::vector<int64_t> out;
    int64_t cur = -1;
    for(const char ch : name)
    {
        if(ch >= '0' && ch <= '9')
        {
            cur = (cur < 0 ? 0 : cur * 10) + (ch - '0');
        }
        else if(cur >= 0)
        {
            out.push_back(cur);
            cur = -1;
        }
    }
    if(cur >= 0)
    {
        out.push_back(cur);
    }
    return out;
}

int64_t divUp(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

int64_t floorDiv(int64_t a, int64_t b)
{
    return a >= 0 ? a / b : -((-a + b - 1) / b);
}

int64_t elementBytes(data_objects::DataType t)
{
    return t == data_objects::DataType::FLOAT ? 4 : 2;
}

/// Bytes of one image: its channels and extents over its strides, first element to one past its last.
int64_t imageBytes(int64_t channels, const Spatial& ext, const Strides& st, int64_t es)
{
    int64_t last = (channels - 1) * st.at(1);
    for(size_t a = 0; a < SPATIAL_DIMS; ++a)
    {
        last += (ext.at(a) - 1) * st.at(a + 2);
    }
    return (last + 1) * es;
}

/// The byte alignment the graph declares for tensor @p uid's pointer, at most 16; 0 if missing.
int64_t pointerAlignment(const MatchContext& context, int64_t uid)
{
    const auto& tensors = context.graph.getTensorMap();
    const auto found = tensors.find(uid);
    if(found == tensors.end() || found->second == nullptr)
    {
        return 0;
    }
    const int64_t declared = found->second->alignment();
    int64_t align = 16;
    while(align > 1 && declared % align != 0)
    {
        align /= 2;
    }
    return align;
}

std::string dtypeKnob(const ConvProblem& p)
{
    return std::string(jitkcDataTypeName(p.dataType));
}

/// What every narrow engine admits: groups 1, compute type f32 (or none: the parse's HALF compute
/// is declined, fp32 sums), one image of each tensor below 2^31 bytes (32-bit offsets in an image).
std::string narrowCommon(const ConvProblem& p, const MatchContext& context)
{
    if(p.groups != 1)
    {
        return "groups other than 1";
    }
    const auto compute = context.graph.getNodeWrapper(0).computeDataType();
    if(compute != data_objects::DataType::UNSET && compute != data_objects::DataType::FLOAT)
    {
        return "a compute type other than f32";
    }
    const int64_t es = elementBytes(p.dataType);
    if(imageBytes(p.c, p.in, p.xStrides, es) >= IMAGE_LIMIT
       || imageBytes(p.k, p.out, p.yStrides, es) >= IMAGE_LIMIT)
    {
        return "an image of 2 GiB or more";
    }
    return {};
}

/// planFor (ConvNarrowPlan.cpp) for forward / backward data: nullopt when the config does not serve
/// the problem.
std::optional<ConvPlan>
    planNarrow(const ConvProblem& p, const MatchContext& context, const KernelDefinition& kernel)
{
    const bool bwd = p.direction == ConvDirection::BACKWARD_DATA;
    const auto atom = atomOf(kernel.getStringMetadata("atom"));
    const auto tile = intsOf(kernel.getStringMetadata("tile"));
    const auto filt = intsOf(kernel.getStringMetadata("filt"));
    if(tile.size() != 6 || filt.size() != 4)
    {
        return std::nullopt;
    }
    const int64_t wr = tile[0];
    const int64_t rb = tile[1];
    const int64_t nw = tile[2];
    const int64_t op = tile[3];
    const bool stream = tile[5] == 1;
    const int64_t fd = filt[0];
    const int64_t fr = filt[1];
    const int64_t fs = filt[2];
    const int64_t sw = filt[3];
    const int64_t ko = kernel.getIntMetadata("ko");
    const int64_t es = elementBytes(p.dataType);
    const int64_t wave = context.deviceProperties.warpSize == 32 ? 32 : 64;
    const int64_t threads = nw * wave;
    const int64_t m = wr * rb;
    const int64_t ncol = (stream ? fd : 1) * ko * fr * fs;
    int64_t ncp = 0;
    if(atom.valu)
    {
        if(m % wave != 0 || threads % m != 0)
        {
            return std::nullopt;
        }
        const int64_t groups = threads / m;
        ncp = groups * divUp(ncol, groups);
    }
    else
    {
        ncp = divUp(ncol, 16) * 16;
    }
    // The kernels' roles: in (streamed, wide) and out (written, narrow).
    const int64_t ci = bwd ? p.k : p.c;
    const Spatial& out = bwd ? p.in : p.out;
    const int64_t pw = p.prePadding[2];
    const int64_t dw = p.dilation[2];
    const int64_t reach = (fs - 1) * dw;
    int64_t tw = 0;
    if(!bwd)
    {
        if(wr - 1 - reach < 0)
        {
            return std::nullopt;
        }
        tw = (wr - 1 - reach) / sw + 1;
    }
    else
    {
        const int64_t first = -floorDiv(-(pw - reach), sw);
        for(int64_t t = sw; t <= wr * sw + reach + sw; t += sw)
        {
            if(floorDiv(t - 1 + pw, sw) - first + 1 > wr)
            {
                break;
            }
            tw = t;
        }
        if(tw == 0)
        {
            return std::nullopt;
        }
    }
    const int64_t pixels = threads * op;
    const int64_t wo = out[2];
    tw = std::min(tw, bwd ? divUp(wo, sw) * sw : wo);
    tw = std::min(tw, bwd ? pixels / sw * sw : pixels);
    if(tw < 1)
    {
        return std::nullopt;
    }
    const int64_t strips = divUp(wo, tw);
    const int64_t ho = out[1];
    const int64_t dOut = out[0];
    const int64_t units = device_units::dispatchUnits(context.deviceProperties);
    const int64_t target = 4 * (units > 0 ? units : 64);
    int64_t rs = std::min(pixels / tw, ho);
    int64_t ds = stream ? dOut : 1;
    const int64_t rowHalo = (fr - 1) * p.dilation[1];
    const int64_t planeHalo = stream ? fd - 1 : 0;
    const auto blocksOf
        = [&](int64_t r, int64_t d) { return p.n * divUp(dOut, d) * divUp(ho, r) * strips; };
    while(blocksOf(rs, ds) < target && (rs > 4 || ds > 1))
    {
        const int64_t rs2 = divUp(rs, 2);
        const int64_t ds2 = divUp(ds, 2);
        const double rowCost
            = rs > 4 ? static_cast<double>(rowHalo + rs2) / static_cast<double>(rs2) : 1e9;
        const double planeCost
            = ds > 1 ? static_cast<double>(planeHalo + ds2) / static_cast<double>(ds2) : 1e9;
        if(rowCost <= planeCost)
        {
            rs = rs2;
        }
        else
        {
            ds = ds2;
        }
    }
    if(rs < 1 || blocksOf(rs, ds) > INT_LIMIT)
    {
        return std::nullopt;
    }
    const int64_t urun = atom.kpl * es >= 16 ? 1 : 16 / (atom.kpl * es);
    const int64_t cstep = atom.ka * urun;
    const int64_t cpad = atom.valu ? ci : divUp(ci, cstep) * cstep;
    const int64_t groups = stream ? 1 : fd;
    const int64_t prepared = groups * cpad * ncp;
    if(prepared > INT_LIMIT)
    {
        return std::nullopt;
    }
    const int64_t inUid = bwd ? p.operands.y : p.operands.x;
    ConvPlan plan;
    plan.workspace = {{"wp", prepared * (atom.valu ? 4 : es)}};
    ConvLaunch prepare;
    prepare.label = "prepare";
    prepare.auxiliary = "conv_narrow_prepare";
    prepare.knobs = {{"dtype", dtypeKnob(p)}, {"layout", std::string(atom.valu ? "valu" : "mma")}};
    prepare.pointers = {{"w", ConvOperand::W, {}}, {"wp", {}, "wp"}};
    prepare.ints = {{"bwd", bwd ? 1 : 0},
                    {"kmax", ko},
                    {"gt", stream ? fd : 1},
                    {"ncp", ncp},
                    {"cpad", cpad},
                    {"prepared", prepared}};
    ConvLaunch main;
    main.label = "main";
    main.pointers = {{"x", ConvOperand::X, {}}, {"y", ConvOperand::Y, {}}, {"wp", {}, "wp"}};
    main.ints
        = {{"in_bytes", imageBytes(ci, bwd ? p.out : p.in, bwd ? p.yStrides : p.xStrides, es)},
           {"cpad", cpad},
           {"tw", tw},
           {"strips", strips},
           {"rs", rs},
           {"bands", divUp(ho, rs)},
           {"dseg", ds},
           {"segs", divUp(dOut, ds)},
           {"in_align", pointerAlignment(context, inUid)}};
    plan.launches = {prepare, main};
    return plan;
}

/// planWrw (ConvNarrowPlan.cpp).
std::optional<ConvPlan>
    planNarrowWrw(const ConvProblem& p, const MatchContext& context, const KernelDefinition& kernel)
{
    const bool sideK = kernel.getStringMetadata("side") == "k";
    const auto atom = atomOf(kernel.getStringMetadata("atom"));
    const auto tile = intsOf(kernel.getStringMetadata("tile"));
    const auto filt = intsOf(kernel.getStringMetadata("filt"));
    if(tile.size() != 4 || filt.size() != 3)
    {
        return std::nullopt;
    }
    const int64_t wr = tile[0];
    const int64_t rb = tile[1];
    const int64_t nw = tile[2];
    const int64_t mpw = tile[3];
    const int64_t fd = filt[0];
    const int64_t fr = filt[1];
    const int64_t fs = filt[2];
    const int64_t ko = kernel.getIntMetadata("ko");
    const int64_t es = elementBytes(p.dataType);
    const int64_t wave = context.deviceProperties.warpSize == 32 ? 32 : 64;
    const int64_t ncol = ko * fd * fr * fs;
    const int64_t ncp = atom.valu ? mpw * divUp(ncol, mpw) : divUp(ncol, 16) * 16;
    const int64_t cpb = atom.valu ? nw * wave / mpw : mpw * nw * 16;
    const Spatial& in = sideK ? p.in : p.out; // the wide operand
    const int64_t ci = sideK ? p.c : p.k;
    const int64_t reachW = (fs - 1) * p.dilation[2];
    const int64_t sw = p.stride[2];
    const int64_t xw = sideK ? (wr - 1 + reachW) / sw + 2 : (wr - 1) * sw + reachW + 1;
    const int64_t strips = divUp(in[2], wr);
    const int64_t bands = divUp(in[1], rb);
    const int64_t steps = p.n * in[0] * bands * strips;
    const int64_t cblocks = divUp(ci, cpb);
    if(steps > INT_LIMIT)
    {
        return std::nullopt;
    }
    const int64_t reported = device_units::dispatchUnits(context.deviceProperties);
    const int64_t units = reported > 0 ? reported : 64;
    int64_t splits
        = std::clamp<int64_t>(divUp(2 * units, cblocks), 1, std::max<int64_t>(1, steps / 4));
    const int64_t partBytes = ci * ncp * 4;
    splits = std::max<int64_t>(1, std::min(splits, PARTIALS_CAP / partBytes));
    if(splits * cblocks > INT_LIMIT)
    {
        return std::nullopt;
    }
    const int64_t dwElems = p.k * p.c * p.filter[0] * p.filter[1] * p.filter[2];
    if(dwElems > INT_LIMIT)
    {
        return std::nullopt;
    }
    ConvPlan plan;
    plan.workspace = {{"part", splits * partBytes}};
    ConvLaunch main;
    main.label = "main";
    main.pointers = {{"x", ConvOperand::X, {}}, {"y", ConvOperand::Y, {}}, {"part", {}, "part"}};
    main.ints = {
        {"in_bytes", imageBytes(ci, in, sideK ? p.xStrides : p.yStrides, es)},
        {"nar_bytes",
         imageBytes(sideK ? p.k : p.c, sideK ? p.out : p.in, sideK ? p.yStrides : p.xStrides, es)},
        {"strips", strips},
        {"bands", bands},
        {"steps", steps},
        {"splits", splits},
        {"cblocks", cblocks},
        {"xw", xw},
        {"in_align", pointerAlignment(context, sideK ? p.operands.x : p.operands.y)}};
    ConvLaunch reduce;
    reduce.label = "reduce";
    reduce.auxiliary = "conv_narrow_wrw_reduce";
    reduce.knobs = {{"dtype", dtypeKnob(p)}};
    reduce.pointers = {{"part", {}, "part"}, {"w", ConvOperand::W, {}}};
    reduce.ints = {{"wide_is_c", sideK ? 1 : 0},
                   {"kmax", ko},
                   {"ncp", ncp},
                   {"splits", splits},
                   {"dw_elems", dwElems}};
    plan.launches = {main, reduce};
    return plan;
}

struct NarrowFwd
{
    static constexpr std::string_view ENGINE = "jitkc:conv_narrow_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_narrow_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
    /// A fused pointwise chain on each f32 output sum before its rounding, at the main kernel's
    /// hook "y" on (n, k, z, p, q), i64 (the shared default); the main launch is the plan's last.
    static constexpr bool FUSION = true;

    static std::string admits(const ConvProblem& p, const MatchContext& context)
    {
        if(p.k < 1 || p.k > MAX_NARROW || p.c <= p.k)
        {
            return "not an output layer (K <= 8 and C > K)";
        }
        return narrowCommon(p, context);
    }
    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }
    static ConvPlan
        plan(const ConvProblem& p, const MatchContext& context, const KernelDefinition& kernel)
    {
        auto planned = planNarrow(p, context, kernel);
        return planned ? *planned : ConvPlan{};
    }
};

struct NarrowBwd
{
    static constexpr std::string_view ENGINE = "jitkc:conv_narrow_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_narrow_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;

    static std::string admits(const ConvProblem& p, const MatchContext& context)
    {
        if(p.c < 1 || p.c > MAX_NARROW || p.k <= p.c)
        {
            return "not a stem input gradient (C <= 8 and K > C)";
        }
        return narrowCommon(p, context);
    }
    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }
    static ConvPlan
        plan(const ConvProblem& p, const MatchContext& context, const KernelDefinition& kernel)
    {
        auto planned = planNarrow(p, context, kernel);
        return planned ? *planned : ConvPlan{};
    }
};

struct NarrowWrw
{
    static constexpr std::string_view ENGINE = "jitkc:conv_narrow_wrw";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_narrow_wrw";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_WEIGHTS;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_WEIGHTS_CONV_ENGINES;

    static std::string admits(const ConvProblem& p, const MatchContext& context)
    {
        const int64_t narrow = std::min(p.c, p.k);
        if(narrow < 1 || narrow > MAX_NARROW || p.c == p.k)
        {
            return "no side of at most 8 channels narrower than the other";
        }
        return narrowCommon(p, context);
    }
    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& /*kernel*/)
    {
        return 1.0;
    }
    static ConvPlan
        plan(const ConvProblem& p, const MatchContext& context, const KernelDefinition& kernel)
    {
        auto planned = planNarrowWrw(p, context, kernel);
        return planned ? *planned : ConvPlan{};
    }
};

} // namespace

std::vector<EngineEntry> enginesOfNarrow()
{
    return {engineEntry<NarrowFwd>(), engineEntry<NarrowBwd>(), engineEntry<NarrowWrw>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
