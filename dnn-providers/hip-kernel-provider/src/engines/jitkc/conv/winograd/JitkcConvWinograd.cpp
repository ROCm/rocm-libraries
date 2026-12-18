// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginLogging.hpp>

#include "engines/jitkc/conv/common/DeviceUnits.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngineFiles.hpp"
#include "engines/jitkc/conv/common/JitkcConvRegistry.hpp"
#include "engines/jitkc/conv/winograd/JitkcConvWinograd.hpp"
#include "engines/kernel_ingestor_engine/packs/PackFeatures.hpp"

/**
 * @file JitkcConvWinograd.cpp
 * @brief jitkc:conv_winograd_{fwd,bwd}{,_bf16,_f43} (JitkcConvWinograd.hpp): the forward-form planner and the
 *        engines' specs. JIT only; the descriptors come from the kernels' hkp_engine.cmake.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv
{

namespace
{

using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_plugin_sdk::ingestor::MatchContext;

constexpr int64_t INT_LIMIT = std::numeric_limits<int32_t>::max();

int64_t divUp(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

bool fitsInt(int64_t value)
{
    return value >= -INT_LIMIT && value <= INT_LIMIT;
}

/// True when @p strides (n, c, d, h, w) are packed in @p order (slot indices, slowest first) for @p extents;
/// extent-1 axes may carry any stride.
bool packedIn(const Strides& strides, const Strides& extents, const std::array<size_t, 4>& order)
{
    int64_t expected = 1;
    for(size_t i = order.size(); i-- > 0;)
    {
        const size_t axis = order[i];
        if(extents[axis] != 1 && strides[axis] != expected)
        {
            return false;
        }
        expected *= extents[axis];
    }
    return true;
}

constexpr std::array<size_t, 4> NCHW_ORDER{0, 1, 3, 4};
constexpr std::array<size_t, 4> NHWC_ORDER{0, 3, 4, 1};

WinogradLayout layoutOf(const Strides& strides, const Strides& extents)
{
    if(packedIn(strides, extents, NCHW_ORDER))
    {
        return WinogradLayout::NCHW;
    }
    if(packedIn(strides, extents, NHWC_ORDER))
    {
        return WinogradLayout::NHWC;
    }
    return WinogradLayout::OTHER;
}

int64_t envPositive(const char* name, int64_t fallback)
{
    // NOLINTNEXTLINE(concurrency-mt-unsafe) -- read-only, as the original engine reads it
    const char* raw = std::getenv(name);
    if(raw == nullptr || *raw == '\0')
    {
        return fallback;
    }
    char* end = nullptr;
    const long long value = std::strtoll(raw, &end, 10);
    return end != nullptr && *end == '\0' && value > 0 ? static_cast<int64_t>(value) : fallback;
}

/// The forward-form input and output as the graph holds them: the tensor, its element strides (n, c, h, w).
struct FormTensors
{
    ConvOperand src = ConvOperand::X;
    ConvOperand dst = ConvOperand::Y;
    std::array<int64_t, 4> srcStrides{};
    std::array<int64_t, 4> dstStrides{};
};

std::array<int64_t, 4> spatial2d(const Strides& s)
{
    return {s[0], s[1], s[3], s[4]};
}

FormTensors formTensors(const ConvProblem& problem)
{
    FormTensors t;
    const bool forward = problem.direction == ConvDirection::FORWARD;
    t.src = forward ? ConvOperand::X : ConvOperand::Y;
    t.dst = forward ? ConvOperand::Y : ConvOperand::X;
    t.srcStrides = spatial2d(forward ? problem.xStrides : problem.yStrides);
    t.dstStrides = spatial2d(forward ? problem.yStrides : problem.xStrides);
    return t;
}

void say(std::string* why, const std::string& text)
{
    if(why != nullptr)
    {
        *why = text;
    }
}

/// The cooperative kernel's waves per SIMD on CDNA (ConvWinogradArgs.h k5CoopCdnaWpe): about 16 mt nt accumulators
/// plus 104 others (120 for bf16's f32 transform, except the stride-2 forward gather), 56 more per transform job past
/// the first, on the unified 512-register file.
int64_t winogradCoopCdnaWpe(int64_t mt, int64_t nt, int64_t kw, bool packed, bool phases)
{
    const int64_t jt = 2 * nt > 4 * kw ? 2 * nt / (4 * kw) : 1;
    const int64_t regs = 16 * mt * nt + (packed || phases ? 104 : 120) + 56 * (jt - 1);
    const int64_t wpe = std::clamp<int64_t>(512 / regs, 1, 8);
    return std::max(wpe, kw);
}

/// LDS bytes of a cooperative block (ConvWinogradArgs.h k5CoopLdsBytes): two V buffers (one with @p single), or
/// the epilogue's Z passes where those are larger.
int64_t winogradCoopLdsBytes(int64_t nt, int64_t kw, int64_t m, bool wave64, bool single)
{
    const int64_t bt = 16 * nt;
    const int64_t vb = 16 * bt * 16;
    const int64_t nvb = single ? 1 : 2;
    const int64_t kwp = kw < 2 ? kw : (m == 2 ? 2 : 1);
    const int64_t zs = wave64 && 4 * m * 16 * kwp * (bt + 4) * 4 <= nvb * vb * 2 ? bt + 4 : bt;
    const int64_t zb = 4 * m * 16 * kwp * zs;
    return std::max(nvb * vb * 2, zb * 4);
}

/// The integer launch values every forward-form stage takes.
std::vector<std::pair<std::string, int64_t>> formInts(const WinogradForm& f,
                                                      const ConvProblem& problem,
                                                      int64_t images,
                                                      int64_t firstImage,
                                                      int64_t th,
                                                      int64_t tw,
                                                      int64_t persistentBlocks)
{
    const auto t = formTensors(problem);
    const auto& w = problem.wStrides;
    return {{"ni", images},
            {"n0", firstImage},
            {"G", f.groups},
            {"ci", f.ci},
            {"co", f.co},
            {"hi", f.hi},
            {"wi", f.wi},
            {"ho", f.ho},
            {"wo", f.wo},
            {"ph", f.ph},
            {"pw", f.pw},
            {"th", th},
            {"tw", tw},
            {"tiles", images * th * tw},
            {"flip", f.flip},
            {"xh", f.xh},
            {"xw", f.xw},
            {"xph", f.xph},
            {"xpw", f.xpw},
            {"s_n", t.srcStrides[0]},
            {"s_c", t.srcStrides[1]},
            {"s_h", t.srcStrides[2]},
            {"s_w", t.srcStrides[3]},
            {"d_n", t.dstStrides[0]},
            {"d_c", t.dstStrides[1]},
            {"d_h", t.dstStrides[2]},
            {"d_w", t.dstStrides[3]},
            {"f_k", w[0]},
            {"f_c", w[1]},
            {"f_r", w[3]},
            {"f_s", w[4]},
            {"pblocks", persistentBlocks}};
}

/// Every pointer param of the forward-form descriptors: the graph's tensors (src / dst at the slice's first
/// image) and the workspace regions (an unused one on the graph's x: every param is bound).
std::vector<PointerBinding> formPointers(const ConvProblem& problem,
                                         const WinogradForm& f,
                                         int64_t firstImage,
                                         bool workspaceV)
{
    const auto t = formTensors(problem);
    const int64_t eb = f.elementBytes;
    std::vector<PointerBinding> p{{"src", t.src, {}, firstImage * t.srcStrides[0] * eb},
                                  {"wt", ConvOperand::W, {}},
                                  {"dst", t.dst, {}, firstImage * t.dstStrides[0] * eb},
                                  {"u", {}, "u"}};
    if(workspaceV)
    {
        p.push_back({"v", {}, "v"});
        p.push_back({"mw", {}, "m"});
    }
    else
    {
        p.push_back({"v", ConvOperand::X, {}});
        p.push_back({"mw", ConvOperand::X, {}});
    }
    return p;
}

/// The forward-form input staged to packed NCHW in a workspace region (coop): the region and its strides.
struct StagedSource
{
    std::string region;
    std::array<int64_t, 4> strides{};
};

ConvLaunch stageLaunch(const std::string& label,
                       const char* stage,
                       const ConvProblem& problem,
                       const WinogradForm& f,
                       int64_t images,
                       int64_t firstImage,
                       int64_t th,
                       int64_t tw,
                       bool workspaceV,
                       int64_t persistentBlocks = 1,
                       const StagedSource* staged = nullptr,
                       int64_t order = 0)
{
    ConvLaunch launch;
    launch.label = label;
    if(std::string_view(stage) != "main")
    {
        launch.knobs = {{"stage", std::string(stage)}};
    }
    launch.pointers = formPointers(problem, f, firstImage, workspaceV);
    launch.ints = formInts(f, problem, images, firstImage, th, tw, persistentBlocks);
    launch.ints.emplace_back("order", order);
    if(staged != nullptr)
    {
        launch.pointers[0]
            = {"src", {}, staged->region, firstImage * staged->strides[0] * f.elementBytes};
        const char* names[] = {"s_n", "s_c", "s_h", "s_w"}; // NOLINT(modernize-avoid-c-arrays)
        for(auto& [name, value] : launch.ints)
        {
            for(size_t i = 0; i < 4; ++i)
            {
                if(name == names[i])
                {
                    value = staged->strides[i];
                }
            }
        }
    }
    return launch;
}

/// A staging launch of the forward-form input (n, c, h, w through @p src strides) into a packed NCHW region:
/// per image a [H W][C] -> [C][H W] transpose for packed channels-last, else the strided copy.
ConvLaunch stagingIn(const ConvProblem& problem,
                     const std::array<int64_t, 4>& src,
                     int64_t n,
                     int64_t c,
                     int64_t h,
                     int64_t w,
                     const std::string& region)
{
    ConvLaunch launch;
    launch.label = "stage_in";
    const auto t = formTensors(problem);
    launch.pointers = {{"src", t.src, {}}, {"dst", ConvOperand::X, region}};
    const std::string dtype(jitkcDataTypeName(problem.dataType));
    const int64_t pixels = h * w;
    const bool channelsLast = src[1] == 1 && src[3] == c && src[2] == w * c && src[0] == pixels * c;
    if(channelsLast)
    {
        launch.auxiliary = "conv_transpose";
        launch.knobs = {{"dtype", dtype}, {"tile", int64_t{64}}};
        launch.ints = {{"batches", n},
                       {"rows", pixels},
                       {"cols", c},
                       {"src_sb", c * pixels},
                       {"src_sr", c},
                       {"dst_sb", c * pixels},
                       {"dst_sr", pixels}};
        return launch;
    }
    launch.auxiliary = "conv_copy_strided";
    launch.knobs = {{"dtype", dtype}, {"unroll", int64_t{2}}};
    const std::array<int64_t, 6> extents{1, 1, n, c, h, w};
    const std::array<int64_t, 6> from{0, 0, src[0], src[1], src[2], src[3]};
    const std::array<int64_t, 6> to{0, 0, c * pixels, pixels, w, 1};
    for(size_t i = 0; i < 6; ++i)
    {
        const std::string axis = std::to_string(i);
        launch.ints.emplace_back("e" + axis, extents[i]);
        launch.ints.emplace_back("s" + axis, from[i]);
        launch.ints.emplace_back("d" + axis, to[i]);
    }
    return launch;
}

/// The multipass plan (the original's planFor, variant MULTIPASS).
ConvPlan multipassPlan(const ConvProblem& problem,
                       const WinogradForm& f,
                       const WinogradConfig& config,
                       const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                       std::string* why)
{
    ConvPlan plan;
    const auto kernelLayout = config.layout == "nhwc" ? WinogradLayout::NHWC : WinogradLayout::NCHW;
    // An nhwc config takes packed channels-last graphs; an nchw config every other layout (the original stages
    // those to NCHW; the port's transforms read them through their strides).
    if(f.activations != kernelLayout
       && (f.activations != WinogradLayout::OTHER || kernelLayout != WinogradLayout::NCHW))
    {
        say(why, "the config reads another activation layout");
        return plan;
    }
    const int64_t m = config.m;
    const int64_t positions = m == 4 ? 36 : 16;
    const int64_t eb = f.elementBytes;
    const int64_t cgi = f.ci / f.groups;
    const int64_t cgo = f.co / f.groups;
    const int64_t th = divUp(f.ho, m);
    const int64_t tw = divUp(f.wo, m);
    const int64_t perImage = th * tw;
    if(perImage < 1 || perImage > INT_LIMIT)
    {
        say(why, "tiles per image past 32 bits");
        return plan;
    }
    const auto uBytes = pack_features::checkedProduct({f.groups, positions, cgo, cgi, eb});
    const auto v1 = pack_features::checkedProduct({f.groups, positions, cgi, perImage, eb});
    const auto m1 = pack_features::checkedProduct({f.groups, positions, cgo, perImage, int64_t{4}});
    if(!uBytes.has_value() || !v1.has_value() || !m1.has_value())
    {
        say(why, "workspace past 64 bits");
        return plan;
    }
    const int64_t cap
        = config.llc ? winogradLlcBytes(device.gcnArchName) / 4 * 3 : winogradWorkspaceLimit();
    if(config.llc && cap == 0)
    {
        say(why, "no last-level cache size for an llc plan");
        return plan;
    }
    const int64_t fixed
        = config.llc ? *uBytes : divUp(*uBytes, WORKSPACE_ALIGNMENT) * WORKSPACE_ALIGNMENT;
    const int64_t room = cap > fixed ? cap - fixed : 0;
    const int64_t slice = std::clamp<int64_t>(room / (*v1 + *m1), 1, f.n);
    if(config.llc && slice >= f.n)
    {
        say(why, "the llc plan would not slice");
        return plan;
    }
    if(slice * perImage > INT_LIMIT)
    {
        say(why, "tiles of a slice past 32 bits");
        return plan;
    }
    plan.workspace = {{"u", *uBytes}, {"v", *v1 * slice}, {"m", *m1 * slice}};
    plan.launches.push_back(stageLaunch("filter", "filter", problem, f, slice, 0, th, tw, true));
    for(int64_t n0 = 0; n0 < f.n; n0 += slice)
    {
        const int64_t images = std::min(slice, f.n - n0);
        const std::string at = std::to_string(n0);
        plan.launches.push_back(
            stageLaunch("input@" + at, "input", problem, f, images, n0, th, tw, true));
        plan.launches.push_back(
            stageLaunch("gemm@" + at, "main", problem, f, images, n0, th, tw, true));
        plan.launches.push_back(
            stageLaunch("output@" + at, "output", problem, f, images, n0, th, tw, true));
        // The hook's n is the graph's own (the kernels add n0).
        plan.epilogueLaunches.emplace_back(plan.launches.size() - 1);
    }
    return plan;
}

/// The fused VALU plan (the original's planFor, variant FUSED).
ConvPlan fusedPlan(const ConvProblem& problem,
                   const WinogradForm& f,
                   const WinogradConfig& config,
                   const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                   std::string* why)
{
    ConvPlan plan;
    const int64_t eb = f.elementBytes;
    const int64_t vw = problem.dataType == DataType::HALF ? 2 : 1;
    const int64_t cgi = f.ci / f.groups;
    const int64_t cgo = f.co / f.groups;
    const int64_t m = config.m;
    const int64_t th = divUp(f.ho, m);
    const int64_t tw = divUp(f.wo, m);
    const int64_t perImage = th * tw;
    const int64_t units = device_units::dispatchUnits(device);
    if(units < 1)
    {
        say(why, "the device reports no units for a persistent grid");
        return plan;
    }
    // The forward phase gather loads whole channels a chunk: 4 virtual channels (phases).
    if(f.mode == 1 && (config.ccv * vw) % 4 != 0)
    {
        say(why, "the stride-2 forward chunk is not whole channels");
        return plan;
    }
    const auto uBytes
        = pack_features::checkedProduct({f.groups, int64_t{16}, divUp(cgi, vw), cgo, int64_t{4}});
    // The input as the launch reads it: (n, c, h, w) through its strides (stride 2 forward: x itself).
    const auto t = formTensors(problem);
    const int64_t inC = f.mode == 1 ? f.ci / 4 : f.ci;
    const int64_t inH = f.mode == 1 ? f.xh : f.hi;
    const int64_t inW = f.mode == 1 ? f.xw : f.wi;
    const int64_t rest = (inC - 1) * t.srcStrides[1] + (inH - 1) * t.srcStrides[2]
                         + (inW - 1) * t.srcStrides[3] + 1;
    const int64_t padding
        = std::max({f.pw, f.ph, f.mode != 0 ? f.xpw : 0, f.mode != 0 ? f.xph : 0});
    if(!uBytes.has_value() || *uBytes > WINOGRAD_FUSED_LIMIT || rest * eb > WINOGRAD_FUSED_LIMIT
       || (padding + 16) * eb >= WINOGRAD_FUSED_MARGIN)
    {
        say(why, "an image or the transformed filter past the fused kernels' 32-bit buffer range");
        return plan;
    }
    // The NaN / Inf fix-up's direct sum reads the filter through 32-bit element offsets.
    const auto& ws = problem.wStrides;
    if((problem.k - 1) * ws[0] + (problem.c / problem.groups - 1) * ws[1] + 2 * ws[3] + 2 * ws[4]
       > INT_LIMIT)
    {
        say(why, "a filter offset past 32 bits");
        return plan;
    }
    int64_t slice = f.n;
    if(t.srcStrides[0] > 0)
    {
        slice
            = std::clamp<int64_t>(1 + (WINOGRAD_FUSED_LIMIT / eb - rest) / t.srcStrides[0], 1, f.n);
    }
    if(slice * perImage > INT_LIMIT)
    {
        slice = std::max<int64_t>(1, INT_LIMIT / perImage);
    }
    plan.workspace = {{"u", *uBytes}};
    plan.launches.push_back(stageLaunch("filter", "filter", problem, f, slice, 0, th, tw, false));
    for(int64_t n0 = 0; n0 < f.n; n0 += slice)
    {
        const int64_t images = std::min(slice, f.n - n0);
        const int64_t items
            = f.groups * divUp(cgo, config.bk) * divUp(images * perImage, config.bt);
        const int64_t blocks = std::clamp<int64_t>(items, 1, units * WINOGRAD_PERSISTENT_PER_UNIT);
        plan.launches.push_back(stageLaunch(
            "fused@" + std::to_string(n0), "main", problem, f, images, n0, th, tw, false, blocks));
        plan.epilogueLaunches.emplace_back(plan.launches.size() - 1);
    }
    return plan;
}

/// The persistent register / matrix plans (coop, sreg, wmma, wreg): the input staged to packed NCHW when its rows are
/// not W-contiguous (the row loads need them), U, the filter pass, then one persistent launch a batch slice (the slice
/// keeps the input span inside the kernels' 32-bit buffer range), each on min(items, units x perUnit) blocks.
ConvPlan rowInputPlan(const ConvProblem& problem,
                      const WinogradForm& f,
                      int64_t m,
                      int64_t uBytes,
                      int64_t bk,
                      int64_t bt,
                      int64_t blocksPerUnit,
                      int64_t order,
                      const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                      std::string* why)
{
    ConvPlan plan;
    const int64_t eb = f.elementBytes;
    const int64_t cgo = f.co / f.groups;
    const int64_t th = divUp(f.ho, m);
    const int64_t tw = divUp(f.wo, m);
    const int64_t perImage = th * tw;
    const int64_t units = device_units::dispatchUnits(device);
    if(units < 1)
    {
        say(why, "the device reports no units for a persistent grid");
        return plan;
    }
    const auto t = formTensors(problem);
    // The input as held: stride 2 forward reads x itself (4 virtual channels a plane).
    const int64_t inC = f.mode == 1 ? f.ci / 4 : f.ci;
    const int64_t inH = f.mode == 1 ? f.xh : f.hi;
    const int64_t inW = f.mode == 1 ? f.xw : f.wi;
    // The row loads need W-contiguous rows; anything else is staged to packed NCHW.
    const bool stage = t.srcStrides[3] != 1;
    std::array<int64_t, 4> strides = t.srcStrides;
    if(stage)
    {
        strides = {inC * inH * inW, inH * inW, inW, 1};
    }
    const int64_t rest = (inC - 1) * strides[1] + (inH - 1) * strides[2] + inW;
    const int64_t padding
        = std::max({f.pw, f.ph, f.mode != 0 ? f.xpw : 0, f.mode != 0 ? f.xph : 0});
    if(uBytes > WINOGRAD_FUSED_LIMIT || rest * eb > WINOGRAD_FUSED_LIMIT
       || (padding + 16) * eb >= WINOGRAD_FUSED_MARGIN)
    {
        say(why, "an image or the transformed filter past the kernel's 32-bit buffer range");
        return plan;
    }
    int64_t slice = f.n;
    if(strides[0] > 0)
    {
        slice = std::clamp<int64_t>(1 + (WINOGRAD_FUSED_LIMIT / eb - rest) / strides[0], 1, f.n);
    }
    if(slice * perImage > INT_LIMIT)
    {
        slice = std::max<int64_t>(1, INT_LIMIT / perImage);
    }
    if(stage)
    {
        plan.workspace.push_back({"in", f.n * strides[0] * eb});
        plan.launches.push_back(stagingIn(problem, t.srcStrides, f.n, inC, inH, inW, "in"));
    }
    plan.workspace.push_back({"u", uBytes});
    const StagedSource staged{"in", strides};
    plan.launches.push_back(stageLaunch("filter", "filter", problem, f, slice, 0, th, tw, false));
    for(int64_t n0 = 0; n0 < f.n; n0 += slice)
    {
        const int64_t images = std::min(slice, f.n - n0);
        const int64_t items = f.groups * divUp(cgo, bk) * divUp(images * perImage, bt);
        if(items > (INT_LIMIT >> 1))
        {
            say(why, "items past 2^30");
            return {};
        }
        const int64_t blocks = std::clamp<int64_t>(items, 1, units * blocksPerUnit);
        plan.launches.push_back(stageLaunch("main@" + std::to_string(n0),
                                            "main",
                                            problem,
                                            f,
                                            images,
                                            n0,
                                            th,
                                            tw,
                                            false,
                                            blocks,
                                            stage ? &staged : nullptr,
                                            order));
        plan.epilogueLaunches.emplace_back(plan.launches.size() - 1);
    }
    return plan;
}

/// The input-channel chunk of the matrix-core persistent kernels (the original's matrixChunk), which U rows pad to:
/// gfx1250's native atoms take 32 (16-bit 16x16x32) or 4 (exact fp32 16x16x4) channels a step; every other WMMA and
/// MFMA atom 16 (k5.wmma chunk(), k5.coop cfg).
int64_t winogradMatrixChunk(const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                            int64_t elementBytes)
{
    if(hipdnn_plugin_sdk::stripArchFeatures(device.gcnArchName) != "gfx1250")
    {
        return 16;
    }
    return elementBytes == 2 ? 32 : 4;
}

/// The cooperative plan (the original's planFor, variant COOP, transform-row layout).
ConvPlan coopPlan(const ConvProblem& problem,
                  const WinogradForm& f,
                  const WinogradConfig& config,
                  const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                  std::string* why)
{
    const int64_t cgi = f.ci / f.groups;
    const int64_t cgo = f.co / f.groups;
    const int64_t ccp = winogradMatrixChunk(device, f.elementBytes);
    const auto uBytes = pack_features::checkedProduct(
        {f.groups, int64_t{16}, divUp(cgo, 16) * 16, divUp(cgi, ccp) * ccp, f.elementBytes});
    if(!uBytes.has_value())
    {
        say(why, "U past 64 bits");
        return {};
    }
    // Blocks a unit holds: RDNA about 1024 resident threads; CDNA by registers (the kernel's waves per SIMD)
    // and LDS (160 KiB a CU on gfx950, 64 KiB earlier). The 16-bin layout (bins 16: kw K waves by waves / kw tile
    // waves) is built for 6 waves a SIMD on the 1536-register RDNA parts, 4 on the others: a grid past what is
    // resident runs a second, partly empty round of persistent blocks.
    const bool cdna = config.catom == "mfma";
    const bool bins16 = config.bins == 16;
    const int64_t wave = cdna ? 64 : 32;
    const int64_t waves = bins16 ? config.waves : 4 * config.kw;
    const int64_t tileWaves = bins16 ? config.waves / config.kw : 1;
    const int64_t threads = waves * wave;
    int64_t perUnit = std::max<int64_t>(1, 1024 / threads);
    if(bins16)
    {
        const std::string arch(hipdnn_plugin_sdk::stripArchFeatures(device.gcnArchName));
        const bool largeFile = arch == "gfx1100" || arch == "gfx1101" || arch == "gfx1151"
                               || arch == "gfx1200" || arch == "gfx1201";
        perUnit = std::max<int64_t>(1, 4 * (largeFile ? 6 : 4) / waves);
    }
    else if(cdna)
    {
        const std::string arch(hipdnn_plugin_sdk::stripArchFeatures(device.gcnArchName));
        const int64_t ldsPerUnit = arch == "gfx950" ? (int64_t{160} << 10) : (int64_t{64} << 10);
        const int64_t byLds
            = ldsPerUnit
              / winogradCoopLdsBytes(config.nt, config.kw, config.m, true, config.sb != 0);
        const int64_t byRegs = arch == "gfx908"
                                   ? perUnit
                                   : winogradCoopCdnaWpe(config.mt,
                                                         config.nt,
                                                         config.kw,
                                                         problem.dataType == DataType::HALF,
                                                         config.m == 3 && f.forward)
                                         / config.kw;
        perUnit = std::max<int64_t>(1, std::min(byLds, byRegs));
    }
    // RDNA: tile blocks fastest where a group's U passes 4 MiB (re-reading it a tile block dominates).
    const int64_t order = !cdna && *uBytes / f.groups >= (int64_t{4} << 20) ? 1 : 0;
    return rowInputPlan(problem,
                        f,
                        config.m,
                        *uBytes,
                        int64_t{16} * config.mt * config.kw,
                        int64_t{16} * config.nt * tileWaves,
                        perUnit,
                        order,
                        device,
                        why);
}

/// The register-operand VALU plan (the original's planFor, variant SREG): U in the fused layout plus one K block the
/// wave-uniform loads of a partial block may read.
ConvPlan sregPlan(const ConvProblem& problem,
                  const WinogradForm& f,
                  const WinogradConfig& config,
                  const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                  std::string* why)
{
    if(f.mode != 0 || config.m != 2)
    {
        say(why, "sreg runs F(2,3) only");
        return {};
    }
    const int64_t vw = problem.dataType == DataType::HALF ? 2 : 1;
    const int64_t cgi = f.ci / f.groups;
    const int64_t cgo = f.co / f.groups;
    const auto u
        = pack_features::checkedProduct({f.groups, int64_t{16}, divUp(cgi, vw), cgo, int64_t{4}});
    if(!u.has_value())
    {
        say(why, "U past 64 bits");
        return {};
    }
    return rowInputPlan(problem,
                        f,
                        2,
                        *u + int64_t{4} * config.bk,
                        config.bk,
                        config.bt,
                        WINOGRAD_PERSISTENT_PER_UNIT,
                        0,
                        device,
                        why);
}

/// The fused WMMA plans (the original's planFor, variants WMMA and WREG; gfx11 / gfx12, F(2,3)): U bin-major
/// [G][16][cgo][cgi rounded up to 16], then the persistent kernel a batch slice. WMMA items hold 32 tiles.
ConvPlan wmmaPlan(const ConvProblem& problem,
                  const WinogradForm& f,
                  const WinogradConfig& config,
                  const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                  std::string* why)
{
    if(f.mode != 0 || config.m != 2)
    {
        say(why, config.variant + " runs F(2,3) only");
        return {};
    }
    const int64_t cgi = f.ci / f.groups;
    const int64_t cgo = f.co / f.groups;
    const int64_t ccp = winogradMatrixChunk(device, f.elementBytes);
    const auto uBytes = pack_features::checkedProduct(
        {f.groups, int64_t{16}, cgo, divUp(cgi, ccp) * ccp, f.elementBytes});
    if(!uBytes.has_value())
    {
        say(why, "U past 64 bits");
        return {};
    }
    return rowInputPlan(problem,
                        f,
                        2,
                        *uBytes,
                        config.bk,
                        config.variant == "wmma" ? int64_t{32} : int64_t{config.bt},
                        WINOGRAD_PERSISTENT_PER_UNIT,
                        0,
                        device,
                        why);
}

/// What the six forward-form engines share.
struct WinogradCommon
{
    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        return winogradGate(problem);
    }

    /// The original's declared fallback order: the llc plan (an extra config, never forced) last.
    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& kernel)
    {
        const auto config = winogradConfigOf(kernel);
        if(!config.has_value())
        {
            return -1.0;
        }
        // The original's declared order: coop, wreg, wmma, then fused before multipass, the llc plan last.
        if(config->variant == "coop")
        {
            return 3.0;
        }
        if(config->variant == "wreg")
        {
            return 2.75;
        }
        if(config->variant == "wmma")
        {
            return 2.5;
        }
        if(config->variant == "fused" || config->variant == "sreg")
        {
            return 2.0;
        }
        return config->llc ? 0.5 : 1.0;
    }

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        std::string why;
        const auto config = winogradConfigOf(kernel);
        ConvPlan plan;
        if(!config.has_value())
        {
            why = "unknown config metadata";
        }
        else
        {
            plan = winogradPlan(problem, *config, context.deviceProperties, &why);
        }
        if(plan.launches.empty())
        {
            HIPDNN_PLUGIN_LOG_INFO("jitkc:conv_winograd declined " << kernel.name << ": " << why);
        }
        return plan;
    }
};

struct WinogradFwd : WinogradCommon
{
    static constexpr bool FUSION = true;
    static constexpr std::string_view ENGINE = "jitkc:conv_winograd_fwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_winograd_fwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::FORWARD;
    static constexpr auto ORDER_AFTER = OTHER_FORWARD_CONV_ENGINES;
};

struct WinogradBwd : WinogradCommon
{
    static constexpr std::string_view ENGINE = "jitkc:conv_winograd_bwd";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_winograd_bwd";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_DATA;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_DATA_CONV_ENGINES;
};

struct WinogradFwdBf16 : WinogradFwd
{
    static constexpr std::string_view ENGINE = "jitkc:conv_winograd_fwd_bf16";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_winograd_fwd_bf16";
};

struct WinogradBwdBf16 : WinogradBwd
{
    static constexpr std::string_view ENGINE = "jitkc:conv_winograd_bwd_bf16";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_winograd_bwd_bf16";
};

struct WinogradFwdF43 : WinogradFwd
{
    static constexpr std::string_view ENGINE = "jitkc:conv_winograd_fwd_f43";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_winograd_fwd_f43";
};

struct WinogradBwdF43 : WinogradBwd
{
    static constexpr std::string_view ENGINE = "jitkc:conv_winograd_bwd_f43";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_winograd_bwd_f43";
};

struct WinogradWrw
{
    static constexpr std::string_view ENGINE = "jitkc:conv_winograd_wrw";
    static constexpr std::string_view SYMBOL_PREFIX = "jitkc.conv_winograd_wrw";
    static constexpr ConvDirection DIRECTION = ConvDirection::BACKWARD_WEIGHTS;
    static constexpr auto ORDER_AFTER = OTHER_BACKWARD_WEIGHTS_CONV_ENGINES;

    static std::string admits(const ConvProblem& problem, const MatchContext& /*context*/)
    {
        auto why = winogradGate(problem);
        if(why.empty() && problem.stride[1] != 1)
        {
            why = "backward weights runs stride 1 only";
        }
        return why;
    }

    /// Matrix atoms ahead of FMA tiles.
    static double score(const ConvProblem& /*problem*/,
                        const MatchContext& /*context*/,
                        const KernelDefinition& kernel)
    {
        const auto config = winogradWrwConfigOf(kernel);
        if(!config.has_value())
        {
            return -1.0;
        }
        return config->atom == "fma" ? 1.0 : 2.0;
    }

    static ConvPlan plan(const ConvProblem& problem,
                         const MatchContext& context,
                         const KernelDefinition& kernel)
    {
        std::string why = "unknown config metadata";
        ConvPlan plan;
        if(const auto config = winogradWrwConfigOf(kernel))
        {
            plan = winogradWrwPlan(problem, *config, context.deviceProperties, &why);
        }
        if(plan.launches.empty())
        {
            HIPDNN_PLUGIN_LOG_INFO("jitkc:conv_winograd_wrw declined " << kernel.name << ": "
                                                                       << why);
        }
        return plan;
    }
};

} // namespace

std::string winogradGate(const ConvProblem& problem)
{
    if(problem.spatialRank != 2)
    {
        return "not a 2-D convolution";
    }
    const int64_t stride = problem.stride[1];
    for(size_t axis = 1; axis < SPATIAL_DIMS; ++axis)
    {
        if(problem.filter[axis] != 3 || problem.stride[axis] != stride
           || problem.dilation[axis] != 1)
        {
            return "not a 3x3 filter of one stride and dilation 1";
        }
    }
    if(stride != 1 && stride != 2)
    {
        return "stride other than 1 and 2";
    }
    for(const int64_t value : {problem.n, problem.c * stride * stride, problem.k, problem.groups})
    {
        if(value < 1 || value > INT_LIMIT)
        {
            return "a channel or batch count past 32 bits";
        }
    }
    for(size_t axis = 1; axis < SPATIAL_DIMS; ++axis)
    {
        if(!fitsInt(problem.in[axis]) || !fitsInt(problem.out[axis] + 1)
           || !fitsInt(problem.prePadding[axis]) || !fitsInt(2 - problem.prePadding[axis])
           || !fitsInt(problem.in[axis] + problem.prePadding[axis]))
        {
            return "an extent or padding past 32 bits";
        }
    }
    return {};
}

WinogradForm winogradForm(const ConvProblem& problem, std::string_view gcnArchName)
{
    WinogradForm f;
    f.forward = problem.direction == ConvDirection::FORWARD;
    f.n = problem.n;
    f.groups = problem.groups;
    f.ci = f.forward ? problem.c : problem.k;
    f.co = f.forward ? problem.k : problem.c;
    const auto& inExtent = f.forward ? problem.in : problem.out;
    const auto& outExtent = f.forward ? problem.out : problem.in;
    f.hi = inExtent[1];
    f.wi = inExtent[2];
    f.ho = outExtent[1];
    f.wo = outExtent[2];
    f.ph = f.forward ? problem.prePadding[1] : 2 - problem.prePadding[1];
    f.pw = f.forward ? problem.prePadding[2] : 2 - problem.prePadding[2];
    f.flip = problem.flipFilter ? 1 : 0;
    f.xh = problem.in[1];
    f.xw = problem.in[2];
    f.xph = problem.prePadding[1];
    f.xpw = problem.prePadding[2];
    f.elementBytes = problem.dataType == DataType::FLOAT ? 4 : 2;
    if(problem.stride[1] == 2)
    {
        if(f.forward)
        {
            f.mode = 1;
            f.ci = 4 * f.ci;
            f.hi = f.ho + 1;
            f.wi = f.wo + 1;
            f.ph = 0;
            f.pw = 0;
        }
        else
        {
            f.mode = 2;
            f.co = 4 * f.co;
            f.ph = 1;
            f.pw = 1;
            f.ho = (problem.in[1] - 1 + problem.prePadding[1]) / 2 + 1;
            f.wo = (problem.in[2] - 1 + problem.prePadding[2]) / 2 + 1;
        }
    }
    const Strides xExtents{problem.n, problem.c, 1, problem.in[1], problem.in[2]};
    const Strides yExtents{problem.n, problem.k, 1, problem.out[1], problem.out[2]};
    if(hipdnn_plugin_sdk::stripArchFeatures(gcnArchName) == "gfx1250")
    {
        // Extent-one axes can match either order: classify the pair jointly.
        if(packedIn(problem.xStrides, xExtents, NCHW_ORDER)
           && packedIn(problem.yStrides, yExtents, NCHW_ORDER))
        {
            f.activations = WinogradLayout::NCHW;
        }
        else if(packedIn(problem.xStrides, xExtents, NHWC_ORDER)
                && packedIn(problem.yStrides, yExtents, NHWC_ORDER))
        {
            f.activations = WinogradLayout::NHWC;
        }
    }
    else
    {
        const auto x = layoutOf(problem.xStrides, xExtents);
        const auto y = layoutOf(problem.yStrides, yExtents);
        f.activations = x == y ? x : WinogradLayout::OTHER;
    }
    return f;
}

int64_t winogradWorkspaceLimit()
{
    return envPositive(WINOGRAD_WORKSPACE_ENV, WINOGRAD_DEFAULT_WORKSPACE_MB) << 20;
}

int64_t winogradLlcBytes(std::string_view gcnArchName)
{
    const int64_t override = envPositive(WINOGRAD_LLC_ENV, 0);
    if(override > 0)
    {
        return override;
    }
    // MALL ("Infinity Cache") sizes; HIP does not report them.
    struct Entry
    {
        std::string_view arch;
        int64_t mib;
    };
    static constexpr std::array<Entry, 6> TABLE{{{"gfx1100", 96},
                                                 {"gfx1101", 64},
                                                 {"gfx1102", 32},
                                                 {"gfx1151", 32},
                                                 {"gfx1200", 32},
                                                 {"gfx1201", 64}}};
    const auto arch = hipdnn_plugin_sdk::stripArchFeatures(gcnArchName);
    for(const auto& entry : TABLE)
    {
        if(entry.arch == arch)
        {
            return entry.mib << 20;
        }
    }
    return 0;
}

std::optional<WinogradConfig> winogradConfigOf(const KernelDefinition& kernel)
{
    try
    {
        WinogradConfig config;
        config.variant = kernel.getStringMetadata("variant");
        config.m = static_cast<int>(kernel.getIntMetadata("m"));
        config.layout = kernel.getStringMetadata("layout");
        config.llc = kernel.getIntMetadata("llc") == 1;
        config.gemmBm = static_cast<int>(kernel.getIntMetadata("gemm_bm"));
        config.gemmBn = static_cast<int>(kernel.getIntMetadata("gemm_bn"));
        config.gemmBk = static_cast<int>(kernel.getIntMetadata("gemm_bk"));
        config.bk = static_cast<int>(kernel.getIntMetadata("bk"));
        config.bt = static_cast<int>(kernel.getIntMetadata("bt"));
        config.ccv = static_cast<int>(kernel.getIntMetadata("ccv"));
        config.tm = static_cast<int>(kernel.getIntMetadata("tm"));
        config.tn = static_cast<int>(kernel.getIntMetadata("tn"));
        config.pf = static_cast<int>(kernel.getIntMetadata("pf"));
        config.catom = kernel.getStringMetadata("catom");
        config.mt = static_cast<int>(kernel.getIntMetadata("mt"));
        config.nt = static_cast<int>(kernel.getIntMetadata("nt"));
        config.kw = static_cast<int>(kernel.getIntMetadata("kw"));
        config.f16math = static_cast<int>(kernel.getIntMetadata("f16math"));
        config.sb = static_cast<int>(kernel.getIntMetadata("sb"));
        config.waves = static_cast<int>(kernel.getIntMetadata("waves"));
        config.bins = static_cast<int>(kernel.getIntMetadata("bins"));
        if(config.variant == "coop"
           && (config.mt < 1 || config.nt < 1 || config.kw < 1
               || (config.bins == 16
                   && (config.waves < config.kw || config.waves % config.kw != 0))))
        {
            return std::nullopt;
        }
        if((config.variant == "fused" && (config.bk < 1 || config.bt < 1 || config.ccv < 1))
           || (config.variant == "sreg" && (config.bk < 1 || config.bt < 1))
           || (config.variant == "wmma" && (config.bk < 1 || config.waves < 1))
           || (config.variant == "wreg"
               && (config.bk < 1 || config.bt < 1 || config.waves < 1 || config.bins < 1)))
        {
            return std::nullopt;
        }
        if(config.m < 2 || config.m > 4 || (config.layout != "nchw" && config.layout != "nhwc"))
        {
            return std::nullopt;
        }
        return config;
    }
    catch(const std::exception&)
    {
        return std::nullopt;
    }
}

ConvPlan winogradPlan(const ConvProblem& problem,
                      const WinogradConfig& config,
                      const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                      std::string* why)
{
    const auto form = winogradForm(problem, device.gcnArchName);
    if((config.m == 3) != (form.mode != 0))
    {
        say(why, "F(3,2) runs stride 2 only");
        return {};
    }
    if(config.variant == "multipass")
    {
        return multipassPlan(problem, form, config, device, why);
    }
    if(config.variant == "fused")
    {
        return fusedPlan(problem, form, config, device, why);
    }
    if(config.variant == "coop")
    {
        return coopPlan(problem, form, config, device, why);
    }
    if(config.variant == "sreg")
    {
        return sregPlan(problem, form, config, device, why);
    }
    if(config.variant == "wmma" || config.variant == "wreg")
    {
        return wmmaPlan(problem, form, config, device, why);
    }
    say(why, "variant " + config.variant + " is not ported");
    return {};
}

std::optional<WinogradWrwConfig> winogradWrwConfigOf(const KernelDefinition& kernel)
{
    try
    {
        WinogradWrwConfig config;
        config.r = static_cast<int>(kernel.getIntMetadata("r"));
        config.optype = kernel.getStringMetadata("optype");
        config.atom = kernel.getStringMetadata("atom");
        config.gemmBm = static_cast<int>(kernel.getIntMetadata("gemm_bm"));
        config.gemmBn = static_cast<int>(kernel.getIntMetadata("gemm_bn"));
        config.gemmBk = static_cast<int>(kernel.getIntMetadata("gemm_bk"));
        config.tm = static_cast<int>(kernel.getIntMetadata("tm"));
        config.tn = static_cast<int>(kernel.getIntMetadata("tn"));
        if((config.r != 2 && config.r != 4 && config.r != 6) || config.gemmBm < 1
           || config.gemmBn < 1 || config.gemmBk < 1 || config.tm < 1 || config.tn < 1)
        {
            return std::nullopt;
        }
        return config;
    }
    catch(const std::exception&)
    {
        return std::nullopt;
    }
}

ConvPlan winogradWrwPlan(const ConvProblem& problem,
                         const WinogradWrwConfig& config,
                         const hipdnn_plugin_sdk::ingestor::DeviceProperties& device,
                         std::string* why)
{
    ConvPlan plan;
    const bool fp32 = problem.dataType == DataType::FLOAT;
    const int64_t r = config.r;
    const int64_t n = problem.n;
    const int64_t ho = problem.out[1];
    const int64_t wo = problem.out[2];
    // fp32 F(3,4) from 2048 products per dW element on. Below that the form's error floor (the fp32 rounding of
    // its transformed operands and of M, grown by the transforms) passes the fp32 band: the original's 512 admits
    // dense 512-channel 20x20 layers at N 2 (800 products), where the original and the port both measure
    // c 4.28 against the band's 4; an fp32 emulation puts c at 3-5.7 from 400 to 1024 products and at most 2.4
    // from 2048 on.
    if(fp32 && r == 4 && n * ho * wo < 2048)
    {
        say(why, "fp32 F(3,4) below 2048 products per dW element");
        return plan;
    }
    const int64_t ob = config.optype == "f32" ? 4 : 2;
    const int64_t eb = problem.dataType == DataType::FLOAT ? 4 : 2;
    const int64_t bm = config.gemmBm;
    const int64_t bn = config.gemmBn;
    const bool fma = config.atom == "fma";
    const int64_t wave = config.atom == "wmma" ? 32 : 64;
    const int64_t threads = fma ? (bm / config.tm) * (bn / config.tn)
                                : (bm / (16 * config.tm)) * (bn / (16 * config.tn)) * wave;
    const int64_t positions = (r + 2) * (r + 2);
    const int64_t groups = problem.groups;
    const int64_t cg = problem.c / groups;
    const int64_t kg = problem.k / groups;
    const int64_t th = divUp(ho, r);
    const int64_t tw = divUp(wo, r);
    const int64_t perImage = th * tw;
    // Packed channels-last x and dy are transposed to packed channels-first a batch slice at a time (the
    // original's k5wTranspose): the transforms' lanes walk tiles along W, so read in place each lane's element
    // would be a channel row apart. Any other layout is read in place through its strides.
    const int64_t hi = problem.in[1];
    const int64_t wi = problem.in[2];
    const auto channelsLast = [](const Strides& s, int64_t ch, int64_t h, int64_t w) {
        return s[1] == 1 && s[4] == ch && s[3] == w * ch && s[0] == h * w * ch;
    };
    const bool stageX = problem.c > 1 && channelsLast(problem.xStrides, problem.c, hi, wi);
    const bool stageY = problem.k > 1 && channelsLast(problem.yStrides, problem.k, ho, wo);
    const int64_t xImage = problem.c * hi * wi;
    const int64_t yImage = problem.k * ho * wo;
    const auto stagedBytes = [&](int64_t images) {
        return (stageX ? images * xImage * eb : 0) + (stageY ? images * yImage * eb : 0);
    };
    // Splits over the tiles: enough blocks for about 2048 threads per unit.
    const int64_t blocks = divUp(kg, bm) * divUp(cg, bn) * groups * positions;
    const int64_t units = std::max<int64_t>(1, device_units::dispatchUnits(device));
    const int64_t target = units * std::max<int64_t>(1, 2048 / std::max<int64_t>(threads, 1));
    const int64_t wantSplits = divUp(target, blocks);
    const auto partPerSplit
        = pack_features::checkedProduct({groups, positions, kg, cg, int64_t{4}});
    if(!partPerSplit.has_value())
    {
        say(why, "partials past 64 bits");
        return plan;
    }
    const auto padded = [](int64_t tiles) { return divUp(tiles, 64) * 64; };
    const int64_t cap = winogradWorkspaceLimit();
    const auto splitsFor
        = [&](int64_t tiles) { return std::clamp<int64_t>(wantSplits, 1, padded(tiles) / 64); };
    const auto fits = [&](int64_t images) {
        const int64_t tiles = images * perImage;
        const int64_t bytes = groups * positions * (cg + kg) * padded(tiles) * ob
                              + splitsFor(tiles) * *partPerSplit + stagedBytes(images)
                              + 5 * WORKSPACE_ALIGNMENT;
        return tiles + 64 <= INT_LIMIT && std::max(bm, bn) * padded(tiles) * ob <= INT_LIMIT
               && bytes <= cap;
    };
    if(perImage > INT_LIMIT || !fits(1))
    {
        say(why, "one image past the workspace limit");
        return plan;
    }
    int64_t slice = n;
    while(slice > 1 && !fits(slice))
    {
        slice = std::min(slice - 1, slice * 7 / 8);
    }
    const int64_t ldt = padded(slice * perImage);
    int64_t splits = splitsFor(slice * perImage);
    const int64_t splitTiles = divUp(divUp(ldt, splits), 64) * 64;
    splits = divUp(ldt, splitTiles);
    plan.workspace = {{"u", groups * positions * kg * ldt * ob},
                      {"v", groups * positions * cg * ldt * ob},
                      {"part", splits * *partPerSplit}};
    if(stageX)
    {
        plan.workspace.push_back({"xs", slice * xImage * eb});
    }
    if(stageY)
    {
        plan.workspace.push_back({"ys", slice * yImage * eb});
    }
    const auto& xs = problem.xStrides;
    const auto& ys = problem.yStrides;
    const auto launch = [&](const std::string& label,
                            const char* stage,
                            int64_t images,
                            int64_t first,
                            bool accumulate) {
        ConvLaunch l;
        l.label = label;
        if(std::string_view(stage) != "main")
        {
            l.knobs = {{"stage", std::string(stage)}};
        }
        l.pointers = {{"x", ConvOperand::X, {}, first * xs[0] * eb},
                      {"dy", ConvOperand::Y, {}, first * ys[0] * eb},
                      {"dw", ConvOperand::W, {}},
                      {"u", {}, "u"},
                      {"v", {}, "v"},
                      {"part", {}, "part"}};
        l.ints = {{"ni", images},
                  {"th", th},
                  {"tw", tw},
                  {"tiles", images * perImage},
                  {"ldt", ldt},
                  {"splits", splits},
                  {"split_tiles", splitTiles},
                  {"accumulate", accumulate ? 1 : 0}};
        return l;
    };
    // A slice of packed channels-last x (or dy) into its region as packed channels-first: per image a
    // [H W][C] -> [C][H W] transpose.
    const std::string dtype(jitkcDataTypeName(problem.dataType));
    const auto transpose = [&](const std::string& label,
                               ConvOperand operand,
                               const char* region,
                               int64_t images,
                               int64_t first,
                               int64_t channels,
                               int64_t pixels) {
        ConvLaunch l;
        l.label = label;
        l.auxiliary = "conv_transpose";
        l.knobs = {{"dtype", dtype}, {"tile", int64_t{64}}};
        l.pointers = {{"src", operand, {}, first * channels * pixels * eb}, {"dst", {}, region}};
        l.ints = {{"batches", images},
                  {"rows", pixels},
                  {"cols", channels},
                  {"src_sb", channels * pixels},
                  {"src_sr", channels},
                  {"dst_sb", channels * pixels},
                  {"dst_sr", pixels}};
        return l;
    };
    for(int64_t n0 = 0; n0 < n; n0 += slice)
    {
        const int64_t images = std::min(slice, n - n0);
        const std::string at = std::to_string(n0);
        auto lx = launch("x@" + at, "x", images, n0, false);
        if(stageX)
        {
            plan.launches.push_back(
                transpose("stage_x@" + at, ConvOperand::X, "xs", images, n0, problem.c, hi * wi));
            lx.pointers[0] = {"x", {}, "xs"};
            lx.ints.insert(lx.ints.end(),
                           {{"x_sn", xImage}, {"x_sc", hi * wi}, {"x_sh", wi}, {"x_sw", 1}});
        }
        plan.launches.push_back(std::move(lx));
        auto ly = launch("dy@" + at, "dy", images, n0, false);
        if(stageY)
        {
            plan.launches.push_back(
                transpose("stage_dy@" + at, ConvOperand::Y, "ys", images, n0, problem.k, ho * wo));
            ly.pointers[1] = {"dy", {}, "ys"};
            ly.ints.insert(ly.ints.end(),
                           {{"y_sn", yImage}, {"y_sk", ho * wo}, {"y_sp", wo}, {"y_sq", 1}});
        }
        plan.launches.push_back(std::move(ly));
        plan.launches.push_back(launch("gemm@" + at, "main", images, n0, n0 > 0));
    }
    // The dW pass: ni is the whole batch (x and dy at image 0), which its non-finite fix-up sums over directly.
    auto out = launch("dw", "out", slice, 0, false);
    for(auto& [name, value] : out.ints)
    {
        if(name == "ni")
        {
            value = n;
        }
    }
    plan.launches.push_back(std::move(out));
    return plan;
}

std::vector<EngineEntry> enginesOfWinograd()
{
    return {engineEntry<WinogradFwd>(),
            engineEntry<WinogradBwd>(),
            engineEntry<WinogradFwdBf16>(),
            engineEntry<WinogradBwdBf16>(),
            engineEntry<WinogradFwdF43>(),
            engineEntry<WinogradBwdF43>(),
            engineEntry<WinogradWrw>()};
}

} // namespace hip_kernel_provider::kernel_ingestor_engine::jitkc_conv

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
