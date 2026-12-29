// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <functional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_plugin_sdk/ingestor/NativeHooks.hpp>

#include "tests/engines/kernel_ingestor_engine/packs/ConvWgradMatcherTestSupport.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/ConvWgradTestCatalog.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGfx950ConvWgradMatchers.cpp
 * @brief hipkernel:Gfx950ConvWgradAot's graph matcher, reached through the registry by the
 *        name its descriptors carry: the problem it binds, and the host gates on the graph
 *        that feed device bounds (dY's dims against the problem, packed NHWC or NCHW
 *        strides on every tensor, one storage dtype) refusing everything outside its
 *        contract, and the workspace NCHW operands' NHWC copies take. The checks the
 *        gfx1250 engine runs too are ConvWgradMatcherTestSupport.hpp's. Host-only.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::wgrad_matcher_test;
using namespace hipdnn_plugin_sdk::ingestor;
namespace vectors = hip_kernel_provider::kernel_ingestor_engine::gfx950_wgrad_test_vectors;

constexpr PackSymbols GFX950_CONV_WGRAD_AOT{"hipkernel:Gfx950ConvWgradAot",
                                            "hipkernel.gfx950_conv_wgrad_aot.graph_match",
                                            "",
                                            "hipkernel.gfx950_conv_wgrad_aot.kernel_match",
                                            "hipkernel.gfx950_conv_wgrad_aot.score",
                                            "hipkernel.gfx950_conv_wgrad_aot.dispatch",
                                            "gfx950_conv_wgrad.dy.uid",
                                            "gfx950_conv_wgrad.x.uid",
                                            "gfx950_conv_wgrad.dw.uid"};
constexpr std::string_view PROBLEM_TOKEN = "_gfx950_conv_wgrad.problem";
constexpr std::string_view NODE_NAME = "gfx950_conv_wgrad_test";

/// dims [N, C, H, W] with packed NCHW strides (a filter as KCYX).
TensorSpec nchw(int64_t n, int64_t c, int64_t h, int64_t w)
{
    return TensorSpec{{n, c, h, w}, {c * h * w, h * w, w, 1}};
}

TEST(TestGfx950ConvWgradGraphMatcher, BindsTheBackwardWeightTensorsAndTheProblem)
{
    expectBindsTheBackwardWeightTensorsAndTheProblem(
        GFX950_CONV_WGRAD_AOT, PROBLEM_TOKEN, gfx950Properties(), NODE_NAME);
}

// Each operand may be packed NCHW (dW as KCYX) on its own or with the others; the problem
// token carries each one's layout (1 NCHW), and the problem is the same as in NHWC.
TEST(TestGfx950ConvWgradGraphMatcher, AcceptsPackedNchwOperandsAndBindsTheirLayouts)
{
    for(const auto& layouts : std::vector<std::array<bool, 3>>{
            {true, false, false}, {false, true, false}, {false, false, true}, {true, true, true}})
    {
        GraphSpec spec;
        for(size_t i = 0; i < layouts.size(); ++i)
        {
            if(layouts[i])
            {
                const auto& dims = spec.tensors[i].dims;
                spec.tensors[i].strides = nchw(dims[0], dims[1], dims[2], dims[3]).strides;
            }
        }
        const GraphFixture fixture(buildGraph(spec, NODE_NAME), gfx950Properties());
        const auto bound = matchesGraph(GFX950_CONV_WGRAD_AOT, fixture.context());
        ASSERT_TRUE(bound);
        const auto& values = std::get<std::vector<int64_t>>(bound->at(std::string(PROBLEM_TOKEN)));
        ASSERT_EQ(values.size(), 21U);
        EXPECT_EQ((std::vector<int64_t>(values.begin() + 3, values.begin() + 17)),
                  (std::vector<int64_t>{2, 14, 14, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1}));
        for(size_t i = 0; i < layouts.size(); ++i)
        {
            EXPECT_EQ(values[18 + i], layouts[i] ? 1 : 0) << i;
        }
    }
}

// A filter covering its whole unpadded NCHW X is the same bytes as a 1x1 conv on
// C * H * W channels: the problem is that view with X and dW NHWC. A grouped conv keeps its
// own problem (the view serves dense convs only).
TEST(TestGfx950ConvWgradGraphMatcher, PlansAFullWindowNchwConvAsAOneByOneConv)
{
    const auto matchOf = [](int64_t groups) {
        GraphSpec spec;
        spec.tensors = {nchw(2, 64, 1, 1), nchw(2, 16, 5, 5), nchw(64, 16 / groups, 5, 5)};
        spec.prePadding = spec.postPadding = {0, 0};
        const GraphFixture fixture(buildGraph(spec, NODE_NAME), gfx950Properties());
        const auto bound = matchesGraph(GFX950_CONV_WGRAD_AOT, fixture.context());
        EXPECT_TRUE(bound) << groups;
        return bound ? std::get<std::vector<int64_t>>(bound->at(std::string(PROBLEM_TOKEN)))
                     : std::vector<int64_t>(21, 0);
    };
    const auto viewed = matchOf(1);
    EXPECT_EQ((std::vector<int64_t>(viewed.begin() + 3, viewed.begin() + 17)),
              (std::vector<int64_t>{2, 1, 1, int64_t{16} * 25, 64, 1, 1, 1, 1, 0, 0, 1, 1, 1}));
    EXPECT_EQ(viewed[19], 0);
    EXPECT_EQ(viewed[20], 0);
    const auto given = matchOf(2);
    EXPECT_EQ((std::vector<int64_t>(given.begin() + 3, given.begin() + 17)),
              (std::vector<int64_t>{2, 5, 5, 16, 64, 5, 5, 1, 1, 0, 0, 1, 1, 2}));
    EXPECT_EQ(given[19], 1);
    EXPECT_EQ(given[20], 1);
}

TEST(TestGfx950ConvWgradGraphMatcher, RefusesTensorsThatDisagreeWithTheProblem)
{
    expectRefusesTensorsThatDisagreeWithTheProblem(
        GFX950_CONV_WGRAD_AOT, gfx950Properties(), NODE_NAME);
}

TEST(TestGfx950ConvWgradKernelMatcher, ServesExactlyWhatTheAdapterServesOverTheCatalog)
{
    expectServesWhatTheAdapterServes<catalog::Gfx950Vectors>(
        GFX950_CONV_WGRAD_AOT,
        hip_kernel_provider::kernel_ingestor_engine::gfx950_wgrad_test_vectors::servedMatrix(),
        gfx950Properties(),
        NODE_NAME,
        3);
}

/// A descriptor id holding @p value in its last bytes.
DescriptorId idOf(uint32_t value)
{
    DescriptorId id{};
    id[0] = 0x3C;
    id[12] = static_cast<uint8_t>(value >> 24U);
    id[13] = static_cast<uint8_t>(value >> 16U);
    id[14] = static_cast<uint8_t>(value >> 8U);
    id[15] = static_cast<uint8_t>(value);
    return id;
}

/// A kpack kernel @p id carrying @p entry's complete metadata (KMD defaults applied), its
/// code read from @p archive, prepared by the engine's KernelPrepareFn as at load.
KernelDefinition
    preparedKernelOf(const catalog::Entry& entry, uint32_t id, const std::string& archive)
{
    KernelDefinition kernel;
    kernel.kernelId = idOf(id);
    kernel.packId = idOf(0);
    kernel.source.kind = KernelSourceKind::KPACK;
    kernel.source.library = archive;
    kernel.name = entry.text("instance_id");
    for(const auto& [field, value] : entry.fields)
    {
        if(const auto* integer = std::get_if<int64_t>(&value))
        {
            kernel.metadata[field] = *integer;
        }
        else
        {
            kernel.metadata[field] = std::get<std::string>(value);
        }
    }
    hip_kernel_provider::kernel_ingestor_engine::registerNativeIngestorSymbols();
    const auto prepareFn
        = KernelPrepareRegistry::tryResolve(std::string(GFX950_CONV_WGRAD_AOT.kernelMatcher));
    EXPECT_NE(prepareFn, nullptr);
    if(prepareFn != nullptr)
    {
        kernel.prepared = prepareFn(kernel);
        kernel.preparedBy = prepareFn;
    }
    return kernel;
}

/// An operand the graph holds NCHW runs through an NHWC copy in the caller's workspace,
/// after the plan's own regions, each copy aligned to 256 bytes; a kernel serves such a
/// graph only where the engine ships the transposes in the kernel's archive. The plan
/// itself is the NHWC one.
TEST(TestGfx950ConvWgradDispatch, NchwOperandsRunThroughNhwcCopiesInTheWorkspace)
{
    // A process-wide registry files transposes by archive: this test's own.
    const std::string archive = "test_gfx950_conv_wgrad_nchw.kpack";
    const wgrad::Problem problem{2, 14, 14, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    // A single-stage implicit GEMM without workspace of its own on the default graph, and
    // without the packed 16-bit atomics the NCHW route refuses.
    const auto& entry = catalog::firstEntry("fp16", [&](const catalog::Entry& candidate) {
        if(!candidate.instance || candidate.isHelper() || candidate.integer("kernel_family") != 0
           || candidate.integer("two_stage") != 0
           || wgrad::usesPacked16BitAtomic(*candidate.instance->implicit))
        {
            return false;
        }
        const auto plan = wgrad::instancePlan(problem, *candidate.instance);
        return plan && plan->workspaceBytes() == 0 && plan->steps.size() == 1;
    });
    const auto kernel = preparedKernelOf(entry, 1, archive);
    const auto& handler = dispatchHandler(GFX950_CONV_WGRAD_AOT);

    GraphSpec nchwSpec;
    for(auto& tensor : nchwSpec.tensors)
    {
        tensor.strides
            = nchw(tensor.dims[0], tensor.dims[1], tensor.dims[2], tensor.dims[3]).strides;
    }
    const GraphFixture fixture(buildGraph(nchwSpec, NODE_NAME), gfx950Properties());
    const auto bound = matchesGraph(GFX950_CONV_WGRAD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    // No transpose in the kernel's archive yet: not served.
    EXPECT_FALSE(matchesKernel(GFX950_CONV_WGRAD_AOT, fixture.context(), kernel, *bound));
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, kernel), 0U);
    EXPECT_THROW(handler.prepare(fixture.context(), *bound, kernel),
                 hipdnn_plugin_sdk::HipdnnPluginException);

    // The tile-shaped transposes of gfx950_conv_wgrad_aot_nchw_transpose.kdp.json.
    auto transposeFields = catalog::parseFields(vectors::DEFAULT_FIELDS, vectors::STRING_FIELDS);
    transposeFields["wave_size"] = int64_t{64};
    transposeFields["pipeline"] = std::string("tile");
    transposeFields["layout"] = std::string("NCHW");
    transposeFields["kernel_family"] = int64_t{2};
    transposeFields["direct_variant"] = std::string("nchw_transpose");
    for(const int64_t width : {1, 2, 4, 8})
    {
        transposeFields["vector_size_a"] = width;
        transposeFields["instance_id"] = "nchw_transpose_v" + std::to_string(width);
        const catalog::Entry transpose{"fp16", transposeFields, std::nullopt};
        preparedKernelOf(transpose, 0x100U + static_cast<uint32_t>(width), archive);
    }
    EXPECT_TRUE(matchesKernel(GFX950_CONV_WGRAD_AOT, fixture.context(), kernel, *bound));
    // dY (2x32x14x14, 25088 bytes) at 0, X (25088 bytes) at 25088, dW (32x32x3x3, 18432
    // bytes) at 50176.
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, kernel), 50176U + 18432U);
    try
    {
        handler.prepare(fixture.context(), *bound, kernel);
        ADD_FAILURE() << "preparation loaded a kernel from a missing archive";
    }
    catch(const std::exception& error)
    {
        // Loading is the first step that can fail: the transposes were all found.
        const std::string message = error.what();
        EXPECT_EQ(message.find("convolution contract"), std::string::npos) << message;
        EXPECT_EQ(message.find("NCHW transpose"), std::string::npos) << message;
    }

    // KCYX dW alone: its copy is the only region.
    GraphSpec dwSpec;
    dwSpec.tensors[2].strides = nchw(32, 32, 3, 3).strides;
    const GraphFixture dwFixture(buildGraph(dwSpec, NODE_NAME), gfx950Properties());
    const auto dwBound = matchesGraph(GFX950_CONV_WGRAD_AOT, dwFixture.context());
    ASSERT_TRUE(dwBound);
    EXPECT_EQ(handler.workspaceBytes(dwFixture.context(), *dwBound, kernel), 18432U);
    // The same graph in NHWC needs none.
    const GraphFixture nhwcFixture(buildGraph(GraphSpec{}, NODE_NAME), gfx950Properties());
    const auto nhwcBound = matchesGraph(GFX950_CONV_WGRAD_AOT, nhwcFixture.context());
    ASSERT_TRUE(nhwcBound);
    EXPECT_EQ(handler.workspaceBytes(nhwcFixture.context(), *nhwcBound, kernel), 0U);
}

/// A single-stage split-K instance (packed 16-bit atomics, one rounding per split) serves
/// an all-NHWC graph but not one with an NCHW operand: the NCHW route takes only instances
/// that round dW once. The catalog ships none, so the kernel is a hand-built one.
TEST(TestGfx950ConvWgradDispatch, NchwOperandsRefuseThePacked16BitAtomicInstances)
{
    const std::string archive = "test_gfx950_conv_wgrad_nchw_atomic.kpack";
    const wgrad::Problem problem{2, 14, 14, 32, 32, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    const auto& singles = catalog::singleStageSplitKEntries("fp16");
    const auto it = std::find_if(singles.begin(), singles.end(), [&](const catalog::Entry& e) {
        return e.instance && wgrad::instancePlan(problem, *e.instance).has_value();
    });
    ASSERT_NE(it, singles.end()) << "no single-stage split-K instance serves the problem";
    const auto& entry = *it;
    ASSERT_TRUE(wgrad::usesPacked16BitAtomic(*entry.instance->implicit));
    const auto kernel = preparedKernelOf(entry, 2, archive);
    auto transposeFields = catalog::parseFields(vectors::DEFAULT_FIELDS, vectors::STRING_FIELDS);
    transposeFields["wave_size"] = int64_t{64};
    transposeFields["pipeline"] = std::string("tile");
    transposeFields["layout"] = std::string("NCHW");
    transposeFields["kernel_family"] = int64_t{2};
    transposeFields["direct_variant"] = std::string("nchw_transpose");
    for(const int64_t width : {1, 2, 4, 8})
    {
        transposeFields["vector_size_a"] = width;
        transposeFields["instance_id"] = "nchw_transpose_v" + std::to_string(width);
        const catalog::Entry transpose{"fp16", transposeFields, std::nullopt};
        preparedKernelOf(transpose, 0x200U + static_cast<uint32_t>(width), archive);
    }
    const GraphFixture nhwcFixture(buildGraph(GraphSpec{}, NODE_NAME), gfx950Properties());
    const auto nhwcBound = matchesGraph(GFX950_CONV_WGRAD_AOT, nhwcFixture.context());
    ASSERT_TRUE(nhwcBound);
    EXPECT_TRUE(matchesKernel(GFX950_CONV_WGRAD_AOT, nhwcFixture.context(), kernel, *nhwcBound));
    GraphSpec nchwSpec;
    for(auto& tensor : nchwSpec.tensors)
    {
        tensor.strides
            = nchw(tensor.dims[0], tensor.dims[1], tensor.dims[2], tensor.dims[3]).strides;
    }
    const GraphFixture fixture(buildGraph(nchwSpec, NODE_NAME), gfx950Properties());
    const auto bound = matchesGraph(GFX950_CONV_WGRAD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    EXPECT_FALSE(matchesKernel(GFX950_CONV_WGRAD_AOT, fixture.context(), kernel, *bound));
}

/// An all-NHWC graph whose dY and X pass the i32 kernel ABI while one image fits: an
/// instance whose slices add into one workspace serves it as batch slices, with the sliced
/// plan's workspace; a single-stage split-K instance (packed 16-bit atomics, hand-built: the
/// catalog ships none) does not.
TEST(TestGfx950ConvWgradDispatch, BatchesPastTheI32AbiRunAsSlices)
{
    const std::string archive = "test_gfx950_conv_wgrad_slices.kpack";
    const wgrad::Problem whole{32, 768, 768, 64, 64, 3, 3, 1, 1, 1, 1, 1, 1, 1};
    ASSERT_FALSE(wgrad::deriveGeometry(whole));
    const auto& sliced = catalog::firstEntry("fp16", [&](const catalog::Entry& candidate) {
        return candidate.instance && !candidate.isHelper()
               && wgrad::batchSplitPlan(whole, *candidate.instance).has_value();
    });
    const auto plan = wgrad::batchSplitPlan(whole, *sliced.instance);
    ASSERT_TRUE(plan);
    const auto& atomic = catalog::singleStageSplitKEntry("fp16");
    ASSERT_TRUE(atomic.instance && atomic.instance->implicit
                && wgrad::usesPacked16BitAtomic(*atomic.instance->implicit));
    const auto slicedKernel = preparedKernelOf(sliced, 3, archive);
    const auto atomicKernel = preparedKernelOf(atomic, 4, archive);
    // Every helper the catalog ships, in the same archive.
    uint32_t helperId = 0x300U;
    for(const auto& entry : catalog::catalog("fp16"))
    {
        if(entry.isHelper())
        {
            preparedKernelOf(entry, helperId++, archive);
        }
    }

    GraphSpec spec;
    spec.tensors = {nhwc(32, 64, 768, 768), nhwc(32, 64, 768, 768), nhwc(64, 64, 3, 3)};
    const GraphFixture fixture(buildGraph(spec, NODE_NAME), gfx950Properties());
    const auto bound = matchesGraph(GFX950_CONV_WGRAD_AOT, fixture.context());
    ASSERT_TRUE(bound);
    const auto& handler = dispatchHandler(GFX950_CONV_WGRAD_AOT);
    EXPECT_TRUE(matchesKernel(GFX950_CONV_WGRAD_AOT, fixture.context(), slicedKernel, *bound))
        << sliced.text("instance_id");
    EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, slicedKernel),
              static_cast<size_t>(plan->workspaceBytes()));
    EXPECT_FALSE(matchesKernel(GFX950_CONV_WGRAD_AOT, fixture.context(), atomicKernel, *bound))
        << atomic.text("instance_id");
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
