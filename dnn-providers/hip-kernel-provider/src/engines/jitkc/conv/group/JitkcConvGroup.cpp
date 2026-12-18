// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/group/JitkcConvGroup.hpp"
#include "engines/kernel_ingestor_engine/packs/PackFeatures.hpp"

/**
 * @file JitkcConvGroup.cpp
 * @brief jitkc:conv_group_fwd / _bwd / _wrw and their _tf32 siblings (JitkcConvGroup.hpp). JIT
 *        only; the descriptors come from `jitkc hipdnn` at build time (conv_group/hkp_engine.cmake,
 *        conv_group_wrw/hkp_engine.cmake).
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;

int64_t ceilDiv(int64_t a, int64_t b)
{
    return (a + b - 1) / b;
}

/// An integer field of the UKD's metadata (its knob vector); 0 when absent.
int64_t intOf(const KernelDefinition& kernel, const char* field)
{
    const auto value = kernel.tryGetMetadata(field);
    const auto* v = value.has_value() ? std::get_if<int64_t>(&*value) : nullptr;
    return v != nullptr ? *v : 0;
}

std::string stringOf(const KernelDefinition& kernel, const char* field)
{
    const auto value = kernel.tryGetMetadata(field);
    const auto* v = value.has_value() ? std::get_if<std::string>(&*value) : nullptr;
    return v != nullptr ? *v : std::string();
}

bool packedAs(const Strides& strides,
              const std::array<int64_t, TENSOR_DIMS>& dims,
              const Strides& want)
{
    for(size_t axis = 0; axis < TENSOR_DIMS; ++axis)
    {
        if(dims.at(axis) > 1 && strides.at(axis) != want.at(axis))
        {
            return false;
        }
    }
    return true;
}

/// Activation dims in (n, c, d, h, w) order.
using Dims = std::array<int64_t, TENSOR_DIMS>;

bool channelsLast(const Strides& strides, const Dims& dims)
{
    const int64_t c = dims[1];
    const int64_t d = dims[2];
    const int64_t h = dims[3];
    const int64_t w = dims[4];
    return packedAs(strides, dims, {d * h * w * c, 1, h * w * c, w * c, c});
}

bool channelsFirst(const Strides& strides, const Dims& dims)
{
    const int64_t c = dims[1];
    const int64_t d = dims[2];
    const int64_t h = dims[3];
    const int64_t w = dims[4];
    return packedAs(strides, dims, {c * d * h * w, d * h * w, h * w, w, 1});
}

int64_t elementBytesOf(hipdnn_flatbuffers_sdk::data_objects::DataType dataType)
{
    return dataType == hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT ? 4 : 2;
}

/// A staging launch of an activation between the graph's layout and packed channels-last: the tiled
/// transpose for packed channels-first, the strided copy for anything else. @p in: graph -> region.
ConvLaunch staging(const std::string& label,
                   const std::string& dtype,
                   ConvOperand operand,
                   const std::string& region,
                   const Strides& strides,
                   const Dims& dims,
                   bool in)
{
    ConvLaunch launch;
    launch.label = label;
    const int64_t n = dims[0];
    const int64_t c = dims[1];
    const int64_t dhw = dims[2] * dims[3] * dims[4];
    const PointerBinding graph{in ? "src" : "dst", operand, {}};
    const PointerBinding staged{in ? "dst" : "src", {}, region};
    launch.pointers = {graph, staged};
    if(channelsFirst(strides, dims))
    {
        // Per image a [C][DHW] <-> [DHW][C] transpose.
        launch.auxiliary = "conv_transpose";
        launch.knobs = {{"dtype", dtype}, {"tile", int64_t{64}}};
        const int64_t rows = in ? c : dhw;
        const int64_t cols = in ? dhw : c;
        launch.ints = {{"batches", n},
                       {"rows", rows},
                       {"cols", cols},
                       {"src_sb", rows * cols},
                       {"src_sr", cols},
                       {"dst_sb", rows * cols},
                       {"dst_sr", rows}};
        return launch;
    }
    launch.auxiliary = "conv_copy_strided";
    launch.knobs = {{"dtype", dtype}, {"unroll", int64_t{2}}};
    const Strides cl{dims[2] * dims[3] * dims[4] * c, 1, dims[3] * dims[4] * c, dims[4] * c, c};
    // Logical order (n, d, h, w, c): the channels-last side is contiguous along the walk's rows.
    const std::array<int, 5> order{0, 2, 3, 4, 1};
    const Strides& src = in ? strides : cl;
    const Strides& dst = in ? cl : strides;
    launch.ints = {{"e0", 1}, {"s0", 0}, {"d0", 0}};
    for(size_t i = 0; i < order.size(); ++i)
    {
        const auto axis = static_cast<size_t>(order.at(i));
        const std::string k = std::to_string(i + 1);
        launch.ints.emplace_back("e" + k, dims.at(axis));
        launch.ints.emplace_back("s" + k, src.at(axis));
        launch.ints.emplace_back("d" + k, dst.at(axis));
    }
    return launch;
}

} // namespace

GroupPhaseAxis
    groupPhaseAxis(int64_t in, int64_t pad, int64_t filter, int64_t stride, int64_t phase)
{
    const auto floorDivUp
        = [](int64_t a, int64_t b) { return a >= 0 ? (a + b - 1) / b : -((-a) / b); };
    const int64_t dmin = floorDivUp(phase + pad - filter + 1, stride);
    GroupPhaseAxis axis;
    axis.out = ceilDiv(in - phase, stride);
    axis.pad = -dmin;
    axis.tapBase = phase + pad - stride * dmin;
    return axis;
}

std::vector<GroupPhase> groupPhases(const ConvProblem& problem)
{
    std::vector<GroupPhase> phases;
    if(problem.direction == ConvDirection::FORWARD)
    {
        GroupPhase phase;
        phase.d = {problem.out[0], problem.prePadding[0], 0};
        phase.h = {problem.out[1], problem.prePadding[1], 0};
        phase.w = {problem.out[2], problem.prePadding[2], 0};
        phases.push_back(phase);
        return phases;
    }
    for(int64_t pt = 0; pt < problem.stride[0]; ++pt)
    {
        for(int64_t pr = 0; pr < problem.stride[1]; ++pr)
        {
            for(int64_t pc = 0; pc < problem.stride[2]; ++pc)
            {
                GroupPhase phase;
                phase.pt = pt;
                phase.pr = pr;
                phase.pc = pc;
                phase.d = groupPhaseAxis(
                    problem.in[0], problem.prePadding[0], problem.filter[0], problem.stride[0], pt);
                phase.h = groupPhaseAxis(
                    problem.in[1], problem.prePadding[1], problem.filter[1], problem.stride[1], pr);
                phase.w = groupPhaseAxis(
                    problem.in[2], problem.prePadding[2], problem.filter[2], problem.stride[2], pc);
                if(phase.d.out >= 1 && phase.h.out >= 1 && phase.w.out >= 1)
                {
                    phases.push_back(phase);
                }
            }
        }
    }
    return phases;
}

int64_t groupLiveTaps(const ConvProblem& problem,
                      const std::vector<GroupPhase>& phases,
                      size_t first,
                      size_t count)
{
    const int64_t tc = ceilDiv(problem.filter[0], problem.stride[0]);
    const int64_t rc = ceilDiv(problem.filter[1], problem.stride[1]);
    const int64_t sc = ceilDiv(problem.filter[2], problem.stride[2]);
    const auto reaches = [](int64_t base, int64_t stride, int64_t k, int64_t filter) {
        const int64_t f = base - stride * k;
        return f >= 0 && f < filter;
    };
    int64_t mask = 0;
    for(size_t q = 0; q < count && first + q < phases.size(); ++q)
    {
        const auto& p = phases.at(first + q);
        for(int64_t td = 0; td < tc; ++td)
            for(int64_t tr = 0; tr < rc; ++tr)
                for(int64_t ts = 0; ts < sc; ++ts)
                    if(reaches(p.d.tapBase, problem.stride[0], td, problem.filter[0])
                       && reaches(p.h.tapBase, problem.stride[1], tr, problem.filter[1])
                       && reaches(p.w.tapBase, problem.stride[2], ts, problem.filter[2]))
                    {
                        mask |= int64_t{1} << (static_cast<int64_t>(q) * tc * rc * sc
                                               + (td * rc + tr) * sc + ts);
                    }
    }
    return mask;
}

int64_t groupLiveTapsParam(int64_t mask)
{
    return static_cast<int32_t>(static_cast<uint32_t>(mask));
}

std::string groupAdmits(const ConvProblem& problem)
{
    if(problem.groups < 2 || problem.c != problem.k || problem.c % problem.groups != 0)
    {
        return "not a grouped convolution with C == K (groups of at least 2)";
    }
    const int64_t cg = problem.c / problem.groups;
    const bool small = cg >= 2 && cg <= 16 && 16 % cg == 0 && problem.c % 16 == 0;
    const bool wide = cg > 16 && cg <= 64 && cg % 8 == 0;
    if(!small && !wide)
    {
        return "channels a group are neither 2-16 (dividing 16) nor 17-64 (a multiple of 8)";
    }
    for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
    {
        if(problem.dilation.at(axis) != 1)
        {
            return "dilation";
        }
    }
    if(problem.stride[1] != problem.stride[2])
    {
        return "row and column strides differ";
    }
    if(problem.direction == ConvDirection::BACKWARD_DATA
       && (problem.stride[0] > 2 || problem.stride[1] > 2))
    {
        return "backward data stride past 2";
    }
    if(problem.filter[1] != 3 || problem.filter[2] != 3
       || (problem.filter[0] != 1 && problem.filter[0] != 3))
    {
        return "the filter is not 3x3, 1x3x3 or 3x3x3";
    }
    return {};
}

ConvPlan groupPlan(const ConvProblem& problem, const KernelDefinition& kernel, bool tf32)
{
    const bool forward = problem.direction == ConvDirection::FORWARD;
    const int64_t t = intOf(kernel, "t");
    const int64_t stride = intOf(kernel, "stride");
    const bool cf = intOf(kernel, "cf") == 1;
    const bool pf = intOf(kernel, "pf") == 1;
    const int64_t nbi = intOf(kernel, "nbi");
    // The config's baked filter and stride classes are the graph's (backward data: its depth taps
    // ceil(t / dstride) too).
    if(t != problem.filter[0] || intOf(kernel, "r") != problem.filter[1]
       || intOf(kernel, "s") != problem.filter[2] || stride != problem.stride[1])
    {
        return {};
    }
    if(!forward && intOf(kernel, "dstride") != (t == 3 ? problem.stride[0] : 1))
    {
        return {};
    }
    const std::string dtype(jitkcDataTypeName(problem.dataType));
    const int64_t eb = elementBytesOf(problem.dataType);
    // Forward gathers x into y; backward data dy (y) into dx (x).
    const ConvOperand gathered = forward ? ConvOperand::X : ConvOperand::Y;
    const ConvOperand written = forward ? ConvOperand::Y : ConvOperand::X;
    const Dims xDims{problem.n, problem.c, problem.in[0], problem.in[1], problem.in[2]};
    const Dims yDims{problem.n, problem.k, problem.out[0], problem.out[1], problem.out[2]};
    const Dims& inDims = forward ? xDims : yDims;
    const Dims& outDims = forward ? yDims : xDims;
    const Strides& inStrides = forward ? problem.xStrides : problem.yStrides;
    const Strides& outStrides = forward ? problem.yStrides : problem.xStrides;
    const bool stageIn = !cf && !channelsLast(inStrides, inDims);
    const bool stageOut = !cf && !channelsLast(outStrides, outDims);
    if(cf && (!channelsFirst(inStrides, inDims) || !channelsFirst(outStrides, outDims)))
    {
        return {};
    }
    const auto phases = groupPhases(problem);
    if(phases.empty())
    {
        return {};
    }
    // Phase fused: row and column stride 2 with all four row / column phases of every depth phase.
    if(pf)
    {
        if(forward || problem.stride[1] != 2 || phases.size() % 4 != 0)
        {
            return {};
        }
        for(size_t i = 0; i < phases.size(); i += 4)
        {
            for(size_t q = 0; q < 4; ++q)
            {
                const auto& p = phases.at(i + q);
                if(p.pr != static_cast<int64_t>(q / 2) || p.pc != static_cast<int64_t>(q % 2)
                   || p.pt != phases.at(i).pt)
                {
                    return {};
                }
            }
        }
    }
    // The kernel's taps: forward the filter's, backward data ceil(F / stride) per axis.
    const int64_t taps = forward ? problem.filter[0] * problem.filter[1] * problem.filter[2]
                                 : ceilDiv(problem.filter[0], problem.stride[0])
                                       * ceilDiv(problem.filter[1], problem.stride[1])
                                       * ceilDiv(problem.filter[2], problem.stride[2]);
    const int64_t expanded
        = nbi > 0 ? problem.groups * nbi * nbi * taps * 256 : problem.c / 16 * taps * 256;
    const int64_t inElems = inDims[0] * inDims[1] * inDims[2] * inDims[3] * inDims[4];
    const int64_t outElems = outDims[0] * outDims[1] * outDims[2] * outDims[3] * outDims[4];
    // Three-bf16: the gather steps XPS (i32) elements between the input's parts, and the split
    // walks the whole input as one i32 run (a_inner): an input past 2^31 - 1 elements is declined.
    if(tf32 && inElems > std::numeric_limits<int32_t>::max())
    {
        return {};
    }

    ConvPlan plan;
    if(stageIn)
    {
        plan.workspace.push_back({"in", inElems * eb});
        plan.launches.push_back(
            staging("stage_in", dtype, gathered, "in", inStrides, inDims, true));
    }
    if(stageOut)
    {
        plan.workspace.push_back({"out", outElems * eb});
    }
    // Each phase's expanded filter: whole multiples of 256 bytes, so the regions are back to back
    // (the phase-fused kernel steps WPS = expanded elements between them).
    const int64_t cg = problem.c / problem.groups;
    for(size_t i = 0; i < phases.size(); ++i)
    {
        const auto& p = phases.at(i);
        const std::string region = "wexp" + std::to_string(i);
        plan.workspace.push_back({region, expanded * eb});
        ConvLaunch expand;
        expand.label = "expand" + std::to_string(i);
        expand.auxiliary = "conv_group_expand";
        expand.knobs = {{"dtype", dtype}};
        expand.pointers = {{"wsrc", ConvOperand::W, {}}, {"wdst", {}, region}};
        expand.ints = {{"sK", problem.wStrides[0]},
                       {"sC", problem.wStrides[1]},
                       {"sT", problem.wStrides[2]},
                       {"sR", problem.wStrides[3]},
                       {"sS", problem.wStrides[4]},
                       {"CG", cg},
                       {"FT", problem.filter[0]},
                       {"FR", problem.filter[1]},
                       {"FS", problem.filter[2]},
                       {"SWAP", forward ? 0 : 1},
                       {"REFLECT", problem.flipFilter ? 1 : 0},
                       {"NBI", nbi}};
        if(forward)
        {
            expand.ints.insert(expand.ints.end(),
                               {{"TC", problem.filter[0]},
                                {"RC", problem.filter[1]},
                                {"SC", problem.filter[2]},
                                {"TB", 0},
                                {"TSTEP", 1},
                                {"RB", 0},
                                {"RSTEP", 1},
                                {"SB", 0},
                                {"SSTEP", 1}});
        }
        else
        {
            expand.ints.insert(expand.ints.end(),
                               {{"TC", ceilDiv(problem.filter[0], problem.stride[0])},
                                {"RC", ceilDiv(problem.filter[1], problem.stride[1])},
                                {"SC", ceilDiv(problem.filter[2], problem.stride[2])},
                                {"TB", p.d.tapBase},
                                {"TSTEP", -problem.stride[0]},
                                {"RB", p.h.tapBase},
                                {"RSTEP", -problem.stride[1]},
                                {"SB", p.w.tapBase},
                                {"SSTEP", -problem.stride[2]}});
        }
        plan.launches.push_back(expand);
    }
    // Three-bf16: the gathered input (whole) and each phase's filter in parts hi | hi' | lo and
    // hi | lo | hi' (conv_tf32_split's patterns 24 and 36).
    const std::string inRegion = stageIn ? "in" : std::string();
    if(tf32)
    {
        plan.workspace.push_back({"xsplit", inElems * 3 * 2});
        for(size_t i = 0; i < phases.size(); ++i)
        {
            const std::string region = "wsplit" + std::to_string(i);
            plan.workspace.push_back({region, expanded * 3 * 2});
            ConvLaunch split;
            split.label = "split" + std::to_string(i);
            split.auxiliary = "conv_tf32_split";
            const PointerBinding wexp{"a_src", {}, "wexp" + std::to_string(i)};
            if(i == 0)
            {
                split.pointers = {{"a_src", gathered, inRegion},
                                  {"a_dst", {}, "xsplit"},
                                  {"b_src", {}, "wexp0"},
                                  {"b_dst", {}, region}};
                split.ints = {{"a_outer", 1},
                              {"a_groups", 1},
                              {"a_cg", 1},
                              {"a_inner", inElems},
                              {"a_pattern", 24},
                              {"b_outer", 1},
                              {"b_groups", 1},
                              {"b_cg", 1},
                              {"b_inner", expanded},
                              {"b_pattern", 36}};
            }
            else
            {
                split.pointers
                    = {wexp, {"a_dst", {}, region}, {"b_src", {}, region}, {"b_dst", {}, region}};
                split.ints = {{"a_outer", 1},
                              {"a_groups", 1},
                              {"a_cg", 1},
                              {"a_inner", expanded},
                              {"a_pattern", 36},
                              {"b_outer", 0},
                              {"b_groups", 0},
                              {"b_cg", 0},
                              {"b_inner", 0},
                              {"b_pattern", 0}};
            }
            plan.launches.push_back(split);
        }
    }
    // The gathers.
    const auto gather = [&](size_t phaseIndex, const GroupPhase& p, const std::string& label) {
        ConvLaunch launch;
        launch.label = label;
        const std::string wexp = (tf32 ? "wsplit" : "wexp") + std::to_string(phaseIndex);
        const PointerBinding src = tf32 ? PointerBinding{"src", {}, "xsplit"}
                                        : PointerBinding{"src", gathered, inRegion};
        const PointerBinding dst
            = stageOut ? PointerBinding{"dst", {}, "out"} : PointerBinding{"dst", written, {}};
        launch.pointers = {src, {"wexp", {}, wexp}, dst};
        launch.ints = {{"ID", inDims[2]},
                       {"IH", inDims[3]},
                       {"IW", inDims[4]},
                       {"OD", p.d.out},
                       {"OH", p.h.out},
                       {"OW", p.w.out},
                       {"SD", forward ? problem.stride[0] : 1},
                       {"PD", p.d.pad},
                       {"PH", p.h.pad},
                       {"PW", p.w.pad},
                       {"YD", outDims[2]},
                       {"YH", outDims[3]},
                       {"YW", outDims[4]},
                       {"YSD", forward ? 1 : problem.stride[0]},
                       {"YSH", forward ? 1 : problem.stride[1]},
                       {"YSW", forward ? 1 : problem.stride[2]},
                       {"YOD", p.pt},
                       {"YOH", pf ? 0 : p.pr},
                       {"YOW", pf ? 0 : p.pc}};
        if(tf32)
        {
            launch.ints.emplace_back("XPS", inElems);
            launch.ints.emplace_back("WPT", expanded);
        }
        return launch;
    };
    if(pf)
    {
        for(size_t i = 0; i < phases.size(); i += 4)
        {
            auto launch = gather(i, phases.at(i), "gather" + std::to_string(i / 4));
            launch.ints.insert(launch.ints.end(),
                               {{"FPH0", phases.at(i).h.pad},
                                {"FPH1", phases.at(i + 2).h.pad},
                                {"FPW0", phases.at(i).w.pad},
                                {"FPW1", phases.at(i + 1).w.pad},
                                {"WPS", expanded}});
            launch.ints.emplace_back("LIVE",
                                     groupLiveTapsParam(groupLiveTaps(problem, phases, i, 4)));
            plan.launches.push_back(launch);
        }
    }
    else
    {
        for(size_t i = 0; i < phases.size(); ++i)
        {
            auto launch = gather(i, phases.at(i), "gather" + std::to_string(i));
            if(!forward && !tf32)
            {
                // The backward-data descriptor declares the phase-fused params; unused here.
                launch.ints.insert(
                    launch.ints.end(),
                    {{"FPH0", 0}, {"FPH1", 0}, {"FPW0", 0}, {"FPW1", 0}, {"WPS", 0}});
            }
            if(!forward)
            {
                launch.ints.emplace_back("LIVE",
                                         groupLiveTapsParam(groupLiveTaps(problem, phases, i, 1)));
            }
            plan.launches.push_back(launch);
        }
    }
    if(stageOut)
    {
        // The fused epilogue runs in the (last) gather, before the copy-out.
        plan.epilogueLaunch = plan.launches.size() - 1;
        plan.launches.push_back(
            staging("stage_out", dtype, written, "out", outStrides, outDims, false));
    }
    return plan;
}

double groupScore(const KernelDefinition& kernel)
{
    const std::string form = stringOf(kernel, "form");
    double base = 1.0;
    if(form == "rows")
    {
        base = 4.0;
    }
    else if(form == "halo")
    {
        base = 3.0;
    }
    else if(form == "wide")
    {
        base = 2.0;
    }
    // Within a form, larger output tiles first (fewer halo re-reads).
    const double tile
        = static_cast<double>(intOf(kernel, "th") * std::max<int64_t>(intOf(kernel, "wp"), 1));
    return base + tile / 1024.0;
}

std::string groupWrwAdmits(const ConvProblem& problem)
{
    if(problem.groups < 2 || problem.c != problem.k || problem.c % problem.groups != 0)
    {
        return "not a grouped convolution with C == K (groups of at least 2)";
    }
    const int64_t cg = problem.c / problem.groups;
    const bool small = cg >= 2 && cg <= 16 && 16 % cg == 0 && problem.c % 16 == 0;
    const bool wide = cg > 16 && cg <= 32 && cg % 8 == 0;
    if(!small && !wide)
    {
        return "channels a group are neither 2-16 (dividing 16) nor 17-32 (a multiple of 8)";
    }
    for(size_t axis = 0; axis < SPATIAL_DIMS; ++axis)
    {
        if(problem.dilation.at(axis) != 1)
        {
            return "dilation";
        }
    }
    if(problem.stride[1] != problem.stride[2])
    {
        return "row and column strides differ";
    }
    if(problem.filter[1] != 3 || problem.filter[2] != 3
       || (problem.filter[0] != 1 && problem.filter[0] != 3))
    {
        return "the filter is not 3x3, 1x3x3 or 3x3x3";
    }
    const Dims xDims{problem.n, problem.c, problem.in[0], problem.in[1], problem.in[2]};
    const Dims yDims{problem.n, problem.k, problem.out[0], problem.out[1], problem.out[2]};
    const bool last
        = channelsLast(problem.xStrides, xDims) && channelsLast(problem.yStrides, yDims);
    const bool first
        = channelsFirst(problem.xStrides, xDims) && channelsFirst(problem.yStrides, yDims);
    if(!last && !first)
    {
        return "x and dy are not both packed channels-last or both packed channels-first";
    }
    return {};
}

int64_t groupWrwSplits(int64_t blocks, int64_t tiles, int64_t partialElements, int64_t units)
{
    constexpr int64_t MAX_SPLITS = 65535;
    const int64_t unitCount = std::max<int64_t>(units, 1);
    const int64_t blockCount = std::max<int64_t>(blocks, 1);
    int64_t wanted = ceilDiv(unitCount * WRW_BLOCKS_PER_UNIT, blockCount);
    wanted = std::min({wanted, std::max<int64_t>(1, tiles / 4), MAX_SPLITS});
    const int64_t maxSplits = WRW_PARTIAL_BYTES_CAP / 4 / std::max<int64_t>(partialElements, 1);
    wanted = std::max<int64_t>(1, std::min(wanted, maxSplits));
    // Whole rounds of blocks over the units: of wanted / 2 .. wanted splits, the one whose grid
    // leaves the least of its last round idle (the most splits on a tie).
    int64_t best = wanted;
    double bestUse = -1;
    for(int64_t s = wanted; s >= std::max({int64_t{1}, wanted / 2, wanted - 64}); --s)
    {
        const double work = static_cast<double>(blockCount) * static_cast<double>(s);
        const double rounds = std::ceil(work / static_cast<double>(unitCount));
        const double use = work / (rounds * static_cast<double>(unitCount));
        if(use > bestUse + 1e-9)
        {
            best = s;
            bestUse = use;
        }
    }
    return best;
}

int64_t groupWrwReduceGroups(int64_t splits)
{
    int64_t groups = 1;
    while(groups < splits && groups < WRW_REDUCE_GROUPS_MAX)
    {
        groups *= 2;
    }
    return groups;
}

ConvPlan groupWrwPlan(const ConvProblem& problem, const KernelDefinition& kernel, int64_t units)
{
    const Dims xDims{problem.n, problem.c, problem.in[0], problem.in[1], problem.in[2]};
    const Dims yDims{problem.n, problem.k, problem.out[0], problem.out[1], problem.out[2]};
    const bool cf = intOf(kernel, "cf") == 1;
    const bool layoutFits
        = cf ? channelsFirst(problem.xStrides, xDims) && channelsFirst(problem.yStrides, yDims)
             : channelsLast(problem.xStrides, xDims) && channelsLast(problem.yStrides, yDims);
    if(!layoutFits || intOf(kernel, "stride") != problem.stride[1])
    {
        return {};
    }
    const std::string form = stringOf(kernel, "form");
    const int64_t th = intOf(kernel, "th");
    const int64_t tw = intOf(kernel, "tw");
    if(th < 1 || tw < 1)
    {
        return {};
    }
    const int64_t cg = problem.c / problem.groups;
    const int64_t taps = problem.filter[0] * problem.filter[1] * problem.filter[2];
    const int64_t partialElements = problem.c * cg * taps;
    const int64_t tiles
        = problem.n * problem.out[0] * ceilDiv(problem.out[1], th) * ceilDiv(problem.out[2], tw);
    const int64_t nbo = std::max<int64_t>(intOf(kernel, "nbo"), 1);
    const int64_t channelTiles = form == "wide"
                                     ? intOf(kernel, "nbi") / nbo * problem.groups
                                     : problem.c / std::max<int64_t>(16 * intOf(kernel, "cb"), 1);
    // One split: the kernel writes dw itself, with no workspace and no reduce launch.
    const int64_t splits
        = groupWrwSplits(channelTiles * problem.filter[0], tiles, partialElements, units);
    ConvLaunch launch;
    launch.label = "wrw";
    launch.pointers = {{"x", ConvOperand::X, {}},
                       {"dy", ConvOperand::Y, {}},
                       splits > 1 ? PointerBinding{"partial", {}, "partial"}
                                  : PointerBinding{"partial", ConvOperand::W, {}},
                       {"dw", ConvOperand::W, {}}};
    launch.ints = {{"ID", problem.in[0]},
                   {"IH", problem.in[1]},
                   {"IW", problem.in[2]},
                   {"OD", problem.out[0]},
                   {"OH", problem.out[1]},
                   {"OW", problem.out[2]},
                   {"SD", problem.stride[0]},
                   {"PD", problem.prePadding[0]},
                   {"PH", problem.prePadding[1]},
                   {"PW", problem.prePadding[2]},
                   {"FT", problem.filter[0]},
                   {"SPLITS", splits},
                   {"DIRECT", splits == 1 ? 1 : 0},
                   {"REFLECT", problem.flipFilter ? 1 : 0},
                   {"sK", problem.wStrides[0]},
                   {"sC", problem.wStrides[1]},
                   {"sT", problem.wStrides[2]},
                   {"sR", problem.wStrides[3]},
                   {"sS", problem.wStrides[4]}};
    ConvPlan plan;
    plan.launches.push_back(launch);
    if(splits > 1)
    {
        plan.workspace.push_back({"partial", splits * partialElements * 4});
        ConvLaunch reduce;
        reduce.label = "reduce";
        reduce.auxiliary = "conv_split_reduce";
        reduce.knobs = {{"otype", std::string(jitkcDataTypeName(problem.dataType))},
                        {"groups", groupWrwReduceGroups(splits)},
                        {"blend", false},
                        {"depth", int64_t{4}}};
        reduce.pointers = {{"partial", {}, "partial"}, {"y", ConvOperand::W, {}}};
        reduce.ints = {{"e0", 1},
                       {"e1", problem.c},
                       {"e2", cg},
                       {"e3", problem.filter[0]},
                       {"e4", problem.filter[1]},
                       {"e5", problem.filter[2]},
                       {"slab", partialElements},
                       {"splits", splits},
                       {"y_s0", 0},
                       {"y_s1", problem.wStrides[0]},
                       {"y_s2", problem.wStrides[1]},
                       {"y_s3", problem.wStrides[2]},
                       {"y_s4", problem.wStrides[3]},
                       {"y_s5", problem.wStrides[4]}};
        reduce.floats = {{"alpha", 1.0}, {"beta", 0.0}};
        plan.launches.push_back(reduce);
    }
    return plan;
}

std::string groupWrwTf32Admits(const ConvProblem& problem)
{
    if(problem.dataType != hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
    {
        return "three-bf16 serves fp32 graphs";
    }
    if(problem.c / std::max<int64_t>(problem.groups, 1) <= 16)
    {
        return "three-bf16 serves wide groups (as the forward and backward-data siblings)";
    }
    if(problem.n > std::numeric_limits<int32_t>::max() / 3)
    {
        return "three times the images pass 32 bits";
    }
    return groupWrwAdmits(problem);
}

ConvPlan groupWrwTf32Plan(const ConvProblem& problem, const KernelDefinition& kernel, int64_t units)
{
    const auto images = pack_features::checkedMultiply(problem.n, 3);
    const auto xImage
        = pack_features::checkedProduct({problem.c, problem.in[0], problem.in[1], problem.in[2]});
    const auto yImage = pack_features::checkedProduct(
        {problem.k, problem.out[0], problem.out[1], problem.out[2]});
    if(!images.has_value() || !xImage.has_value() || !yImage.has_value())
    {
        return {};
    }
    const auto xBytes = pack_features::checkedProduct({*images, *xImage, 2});
    const auto yBytes = pack_features::checkedProduct({*images, *yImage, 2});
    if(!xBytes.has_value() || !yBytes.has_value())
    {
        return {};
    }
    // The parts, image-outermost: 3 N packed images of the graph's layout.
    ConvProblem parts = problem;
    parts.n = *images;
    parts.xStrides[0] = *xImage;
    parts.yStrides[0] = *yImage;
    ConvPlan plan = groupWrwPlan(parts, kernel, units);
    if(plan.launches.empty())
    {
        return plan;
    }
    auto& wrw = plan.launches.front();
    for(auto& binding : wrw.pointers)
    {
        if(binding.param == "x" || binding.param == "dy")
        {
            binding = PointerBinding(binding.param, {}, binding.param == "x" ? "xs" : "ys");
        }
    }
    wrw.ints.emplace_back("N", *images);
    ConvLaunch split;
    split.label = "split";
    split.auxiliary = "conv_tf32_split";
    split.pointers = {{"a_src", ConvOperand::X, {}},
                      {"a_dst", {}, "xs"},
                      {"b_src", ConvOperand::Y, {}},
                      {"b_dst", {}, "ys"}};
    split.ints = {{"a_outer", 1},
                  {"a_groups", 1},
                  {"a_cg", problem.n},
                  {"a_inner", *xImage},
                  {"a_pattern", GROUP_WRW_TF32_X_PATTERN},
                  {"b_outer", 1},
                  {"b_groups", 1},
                  {"b_cg", problem.n},
                  {"b_inner", *yImage},
                  {"b_pattern", GROUP_WRW_TF32_DY_PATTERN}};
    plan.launches.insert(plan.launches.begin(), split);
    plan.workspace.insert(plan.workspace.begin(), {{"xs", *xBytes}, {"ys", *yBytes}});
    return plan;
}

namespace
{

struct GroupCommon
{
    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        return groupAdmits(problem);
    }

    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& kernel)
    {
        return groupScore(kernel);
    }
};

struct GroupFwd : GroupCommon
{
    static constexpr bool FUSION = true;
    static constexpr std::string_view ENGINE = "jitkc:conv_group_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_group_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& /*context*/,
                         const KernelDefinition& kernel)
    {
        return groupPlan(problem, kernel, false);
    }
};

struct GroupBwd : GroupCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_group_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_group_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& /*context*/,
                         const KernelDefinition& kernel)
    {
        return groupPlan(problem, kernel, false);
    }
};

/// Three-bf16 (TF32) siblings: fp32 graphs, wide groups, on the bf16 atoms.
struct GroupTf32Common : GroupCommon
{
    static std::string admits(const ConvProblem& problem, const MatchContext& context)
    {
        if(problem.dataType != hipdnn_flatbuffers_sdk::data_objects::DataType::FLOAT)
        {
            return "three-bf16 serves fp32 graphs";
        }
        if(problem.c / std::max<int64_t>(problem.groups, 1) <= 16)
        {
            return "three-bf16 serves wide groups (small groups measured slower than exact)";
        }
        return GroupCommon::admits(problem, context);
    }
};

struct GroupFwdTf32 : GroupTf32Common
{
    static constexpr bool FUSION = true;
    static constexpr std::string_view ENGINE = "jitkc:conv_group_fwd_tf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_group_fwd_tf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& /*context*/,
                         const KernelDefinition& kernel)
    {
        return groupPlan(problem, kernel, true);
    }
};

struct GroupBwdTf32 : GroupTf32Common
{
    static constexpr std::string_view ENGINE = "jitkc:conv_group_bwd_tf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_group_bwd_tf32";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& /*context*/,
                         const KernelDefinition& kernel)
    {
        return groupPlan(problem, kernel, true);
    }
};

struct GroupWrw
{
    static constexpr std::string_view ENGINE = "jitkc:conv_group_wrw";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_group_wrw";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_WEIGHTS;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_WEIGHTS_CONV_ENGINES;

    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        return groupWrwAdmits(problem);
    }

    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& kernel)
    {
        const std::string form = stringOf(kernel, "form");
        return (form == "fma" ? 1.0 : 2.0)
               + static_cast<double>(intOf(kernel, "th") * intOf(kernel, "tw")) / 1024.0;
    }

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        return groupWrwPlan(problem, kernel, device_units::dispatchUnits(context.deviceProperties));
    }
};

/// The three-bf16 (TF32) sibling of conv_group_wrw: fp32 graphs, wide groups, on the bf16 atom.
struct GroupWrwTf32 : GroupWrw
{
    static constexpr std::string_view ENGINE = "jitkc:conv_group_wrw_tf32";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_group_wrw_tf32";

    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        return groupWrwTf32Admits(problem);
    }

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        return groupWrwTf32Plan(
            problem, kernel, device_units::dispatchUnits(context.deviceProperties));
    }
};

} // namespace

std::vector<EngineEntry> enginesOfGroup()
{
    return {engineEntry<GroupFwd>(),
            engineEntry<GroupBwd>(),
            engineEntry<GroupFwdTf32>(),
            engineEntry<GroupBwdTf32>(),
            engineEntry<GroupWrw>(),
            engineEntry<GroupWrwTf32>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
