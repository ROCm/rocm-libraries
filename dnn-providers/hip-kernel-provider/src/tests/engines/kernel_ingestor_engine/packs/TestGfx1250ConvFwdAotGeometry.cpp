// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "engines/kernel_ingestor_engine/packs/Gfx1250ConvFwdGeometry.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx1250ConvFwdAotTestCatalog.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/Gfx1250ConvFwdAotTestVectors.hpp"

/**
 * @file TestGfx1250ConvFwdAotGeometry.cpp
 * @brief hipkernel:Gfx1250ConvFwdAot's port of rocKE's dispatcher, on every catalog
 *        instance: each serves and plans exactly what the packaging adapter does.
 *
 * The engine decides per graph which kernels serve it and how each launches, through its
 * C++ port of rocKE's dispatcher (Gfx1250ConvFwdGeometry.hpp, servedPlan) over each
 * kernel's KMD fields. Gfx1250ConvFwdAotTestVectors.hpp, generated through the packaging
 * adapter (make_conv_aot_test_vectors.py --arch gfx1250 --header), holds every instance's
 * KMD fields, a problem set and, per instance, how many problems it serves and an FNV-1a
 * digest of every served problem's launch plan (grid, block, every kernel argument,
 * workspaces). This suite decodes each instance as the engine's prepare step does and
 * recomputes both, so a port that drifts from the committed vectors fails here rather than
 * launching a wrong grid. It reads only that header: a list or adapter change that leaves
 * the header stale is caught by the tooling test
 * test_make_conv_aot_test_vectors.py::test_the_golden_header_regenerates_from_the_in_tree_adapter.
 */
// The port's gfx1250 limits and kernel budgets are restated by hand in the engine headers;
// the generated vector header carries rocKE's values (arch_specs.json and the builders'
// budgets), so a drift on either side fails the build.
namespace pinned = ::gfx1250_conv_fwd_aot_vectors;
namespace port = ::hip_kernel_provider::kernel_ingestor_engine::gfx1250_conv_fwd;
static_assert(port::GFX1250_WAVE_SIZE == pinned::WAVE_SIZE);
static_assert(port::GFX1250_LDS_BYTES == pinned::LDS_CAPACITY_BYTES);
static_assert(port::GFX1250_MAX_THREADS_PER_BLOCK == pinned::MAX_THREADS_PER_BLOCK);
static_assert(port::WMMA_K == pinned::WMMA_K);
static_assert(port::CH_PAD == pinned::CH_PAD);
static_assert(port::GSTREAM_VGPR_BUDGET == pinned::GSTREAM_VGPR_BUDGET);
static_assert(port::TAPOUTER_VGPR_BUDGET == pinned::TAPOUTER_VGPR_BUDGET);
static_assert(port::direct_fwd_wmma::VGPR_BUDGET == pinned::FWD_WMMA_VGPR_BUDGET);
static_assert(port::direct_fwd_wmma::POLY_ZERO_LANE_CH == pinned::POLY_ZERO_LANE_CH);
static_assert(port::SMALL_WMMA_VGPR_BUDGET == pinned::SMALL_WMMA_VGPR_BUDGET);
static_assert(port::SMALLC_MAX_C == pinned::SMALLC_MAX_C);
static_assert(port::SMALLK_MAX_K == pinned::SMALLK_MAX_K);
static_assert(port::MAX_GRID_DIM == pinned::DW_FWD_WMMA_MAX_GRID_DIM);
static_assert(port::MAX_GRID_DIM == pinned::SMALL_WMMA_MAX_GRID_DIM);
static_assert(port::MAX_GRID_DIM == pinned::DIRECT_MAX_GRID_DIM);
static_assert(port::I32_MAX == pinned::I32_MAX);
static_assert(port::depthwise_detail::MAX_FILTER == pinned::DW_MAX_KH);
static_assert(port::depthwise_detail::MAX_FILTER == pinned::DW_MAX_KW);
static_assert(port::depthwise_detail::MAX_PRELOAD_TAPS == pinned::DW_MAX_PRELOAD_TAPS);
static_assert(port::depthwise_detail::CPL_MAX_ACC == pinned::DW_CPL_MAX_ACC);
static_assert(port::depthwise_detail::TILED_REG_BUDGET == pinned::DW_TILED_REG_BUDGET);
static_assert(port::depthwise_detail::TILED_UNROLL_MAX_FMAS == pinned::DW_TILED_UNROLL_MAX_FMAS);

namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing::gfx1250_conv_fwd_aot;

constexpr uint64_t FNV_OFFSET = 0xCBF29CE484222325ULL;
constexpr uint64_t FNV_PRIME = 0x100000001B3ULL;

uint64_t fnv1a(uint64_t digest, const std::string& text)
{
    for(const auto byte : text)
    {
        digest = (digest ^ static_cast<uint8_t>(byte)) * FNV_PRIME;
    }
    return digest;
}
/// The plan as the generator's canonical_plan() spells it: per step
/// `kernel|gx,gy,gz|bx|args;`, each argument `name=i:<value>`, `name=p:<buffer>+<offset>`
/// or `name=b:<buffer>`, then `ws:` and the workspaces in name order.
std::string canonicalPlan(const conv::Plan& plan)
{
    std::string out;
    for(const auto& step : plan.steps)
    {
        out += step.kernel + "|" + std::to_string(step.grid[0]) + "," + std::to_string(step.grid[1])
               + "," + std::to_string(step.grid[2]) + "|" + std::to_string(step.block[0]) + "|";
        for(size_t i = 0; i < step.args.size(); ++i)
        {
            const auto& arg = step.args[i];
            out += (i == 0 ? "" : ",") + arg.name + "=";
            if(arg.kind == conv::Arg::Kind::POINTER)
            {
                out += "p:" + arg.buffer + "+" + std::to_string(arg.value);
            }
            else if(arg.kind == conv::Arg::Kind::BYTES)
            {
                out += "b:" + arg.buffer;
            }
            else
            {
                out += "i:" + std::to_string(arg.value);
            }
        }
        out += ';';
    }
    out += "ws:";
    bool first = true;
    for(const auto& [name, bytes] : plan.workspaces)
    {
        out += (first ? "" : ",") + name + "=" + std::to_string(bytes);
        first = false;
    }
    return out;
}

TEST(TestGfx1250ConvFwdAotGeometry, EveryInstancePlansWhatTheAdapterPlans)
{
    ASSERT_FALSE(vectors::KERNELS.empty());
    for(const auto& expected : vectors::KERNELS)
    {
        const auto geometry = instanceGeometry(expected);
        const auto kernel = conv::CatalogKernel::parse(geometry);
        uint64_t digest = FNV_OFFSET;
        int64_t admitted = 0;
        for(size_t index = 0; index < vectors::PROBLEMS.size(); ++index)
        {
            const auto problem = problemAt(index);
            if(problem.dtype != geometry.dtype())
            {
                continue;
            }
            const auto plan = conv::servedPlan(kernel, problem);
            if(!plan)
            {
                continue;
            }
            digest = fnv1a(digest, std::to_string(index) + ":" + canonicalPlan(*plan) + ";");
            ++admitted;
        }
        EXPECT_EQ(admitted, expected.admitted)
            << "instance " << expected.instanceId << " serves another problem set than the adapter";
        EXPECT_EQ(digest, expected.digest)
            << "instance " << expected.instanceId << " plans another launch than the adapter";
    }
}

// The adapter refuses a negative pH or pW (_problem_error), as the dispatcher does
// (_request_errors). The direct view spells an equal column padding as the sentinel -1 and
// an implicit-GEMM instance bakes no padding, so neither refuse() sees it: each instance's
// first served problem with a padding of at least 1 is refused once either axis's padding
// is made -1.
TEST(TestGfx1250ConvFwdAotGeometry, EveryInstanceRefusesANegativePadding)
{
    int64_t directChecked = 0;
    for(const auto& expected : vectors::KERNELS)
    {
        const auto geometry = instanceGeometry(expected);
        const auto kernel = conv::CatalogKernel::parse(geometry);
        for(size_t index = 0; index < vectors::PROBLEMS.size(); ++index)
        {
            const auto problem = problemAt(index);
            if(problem.dtype != geometry.dtype() || problem.padH < 1 || problem.padW < 1
               || !conv::servedPlan(kernel, problem))
            {
                continue;
            }
            auto negativeW = problem;
            negativeW.padW = -1;
            EXPECT_FALSE(conv::servedPlan(kernel, negativeW))
                << "instance " << expected.instanceId << " serves pad_w=-1 (problem " << index
                << ")";
            auto negativeH = problem;
            negativeH.padH = -1;
            EXPECT_FALSE(conv::servedPlan(kernel, negativeH))
                << "instance " << expected.instanceId << " serves pad_h=-1 (problem " << index
                << ")";
            if(kernel.family() != "implicit_gemm")
            {
                ++directChecked;
            }
            break;
        }
    }
    EXPECT_GT(directChecked, 0) << "no direct instance serves a padded problem";
}

// The adapter's _problem_error also refuses groups outside [1, 65535], C or K not divisible
// by groups, and a stride or dilation below 1. servedPlan() refuses them too, before cpg()
// and ho() divide by groups and stride: each instance's first served problem is refused
// once any of them is broken.
TEST(TestGfx1250ConvFwdAotGeometry, EveryInstanceRefusesAMalformedProblem)
{
    const std::vector<std::pair<const char*, void (*)(conv::Problem&)>> breaks = {
        {"groups=0", [](conv::Problem& p) { p.groups = 0; }},
        {"groups=65536",
         [](conv::Problem& p) {
             p.groups = 65536;
             p.c = p.k = 65536;
         }},
        {"C % groups != 0",
         [](conv::Problem& p) {
             p.groups *= 2;
             p.k = p.groups;
             p.c = p.groups + 1;
         }},
        {"K % groups != 0",
         [](conv::Problem& p) {
             p.groups *= 2;
             p.c = p.groups;
             p.k = p.groups + 1;
         }},
        {"stride_h=0", [](conv::Problem& p) { p.strideH = 0; }},
        {"stride_w=0", [](conv::Problem& p) { p.strideW = 0; }},
        {"dilation_h=0", [](conv::Problem& p) { p.dilationH = 0; }},
        {"dilation_w=0", [](conv::Problem& p) { p.dilationW = 0; }},
        // A stride of I32_MAX keeps one output row and the output within i32, so only the
        // padded or effective filter extent above i32 is malformed.
        {"padded height > i32",
         [](conv::Problem& p) {
             p.padH = (conv::I32_MAX - p.h) / 2 + 1;
             p.strideH = conv::I32_MAX;
         }},
        {"padded width > i32",
         [](conv::Problem& p) {
             p.padW = (conv::I32_MAX - p.w) / 2 + 1;
             p.strideW = conv::I32_MAX;
         }},
        {"effective filter height > i32",
         [](conv::Problem& p) {
             p.dilationH = conv::I32_MAX;
             p.padH = conv::I32_MAX;
             p.strideH = conv::I32_MAX;
         }},
    };
    int64_t checked = 0;
    for(const auto& expected : vectors::KERNELS)
    {
        const auto geometry = instanceGeometry(expected);
        const auto kernel = conv::CatalogKernel::parse(geometry);
        for(size_t index = 0; index < vectors::PROBLEMS.size(); ++index)
        {
            const auto problem = problemAt(index);
            if(problem.dtype != geometry.dtype() || !conv::servedPlan(kernel, problem))
            {
                continue;
            }
            for(const auto& [name, breakIt] : breaks)
            {
                auto broken = problem;
                breakIt(broken);
                EXPECT_FALSE(conv::servedPlan(kernel, broken))
                    << "instance " << expected.instanceId << " serves " << name << " (problem "
                    << index << ")";
            }
            ++checked;
            break;
        }
    }
    EXPECT_GT(checked, 0) << "no instance serves a golden problem";
}

/// A depthwise problem on dw_wmma instance @p g's compiled filter and padding with @p n
/// images and @p ho output rows (one output column, 8 groups).
conv::Problem dwWmmaProblem(const conv::InstanceGeometry& g, int64_t n, int64_t ho)
{
    conv::Problem p;
    p.n = n;
    p.c = 8;
    p.k = 8;
    p.groups = 8;
    p.y = g.integer("filter_h");
    p.x = g.integer("filter_w");
    p.padH = g.integer("pad_h");
    p.padW = g.integer("pad_w");
    p.h = ho + p.y - 1 - 2 * p.padH;
    p.w = p.x - 2 * p.padW;
    p.dtype = g.dtype();
    return p;
}

// A dw_wmma binary is shape-generic: N and Ho are kernel arguments and its grid Z is
// ceil(N / w_fold) * ceil(Ho / block_h) of the runtime problem. Every dw_wmma instance
// serves a small build-sized problem and a runtime problem at grid Z 65535, in N and in
// Ho; at 65536 its own rule (dwFwdWmmaReason's grid Z check, run by refuse() on the
// runtime problem) refuses it, and servedPlan() does not serve it. The adapter's twin is
// test_gfx1250_conv_fwd_aot_packaging.py::test_a_dw_wmma_instance_checks_grid_z_on_the_runtime_problem.
TEST(TestGfx1250ConvFwdAotGeometry, EveryDwWmmaInstanceChecksGridZOnTheRuntimeProblem)
{
    constexpr int64_t CAP = 65535;
    int64_t checked = 0;
    for(const auto& expected : vectors::KERNELS)
    {
        const auto geometry = instanceGeometry(expected);
        if(geometry.algorithm() != "direct_dw_fwd_wmma")
        {
            continue;
        }
        const auto kernel = conv::CatalogKernel::parse(geometry);
        const auto dw = conv::DwFwdWmmaKernel::parse(geometry);
        EXPECT_TRUE(conv::servedPlan(kernel, dwWmmaProblem(geometry, 2, 14)))
            << expected.instanceId << " does not serve a small problem";
        const std::array<std::pair<conv::Problem, conv::Problem>, 2> boundaries{
            {{dwWmmaProblem(geometry, dw.wFold * CAP, dw.blockH),
              dwWmmaProblem(geometry, (dw.wFold * CAP) + 1, dw.blockH)},
             {dwWmmaProblem(geometry, dw.wFold, dw.blockH * CAP),
              dwWmmaProblem(geometry, dw.wFold, (dw.blockH * CAP) + 1)}}};
        for(const auto& [atCap, overCap] : boundaries)
        {
            EXPECT_TRUE(conv::servedPlan(kernel, atCap))
                << expected.instanceId << " refuses grid Z 65535 (N " << atCap.n << ", H "
                << atCap.h << ")";
            EXPECT_EQ(kernel.refuse(overCap), conv::Refusal{"grid Z exceeds the hardware cap"})
                << expected.instanceId << " (N " << overCap.n << ", H " << overCap.h << ")";
            EXPECT_FALSE(conv::servedPlan(kernel, overCap))
                << expected.instanceId << " serves grid Z 65536 (N " << overCap.n << ", H "
                << overCap.h << ")";
        }
        ++checked;
    }
    EXPECT_GT(checked, 0) << "the catalog has no dw_wmma instance";
}

TEST(TestGfx1250ConvFwdAotGeometry, EveryInstanceIsOneOfItsOwn)
{
    std::set<std::string> ids;
    for(const auto& expected : vectors::KERNELS)
    {
        EXPECT_EQ(instanceGeometry(expected).label(), expected.instanceId);
        EXPECT_TRUE(ids.insert(expected.instanceId).second)
            << expected.instanceId << " is listed twice";
    }
}

} // namespace
