// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/EngineNames.hpp>

#include "core/ApplicabilityManager.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestTree.hpp"
#include "engines/jitkc/conv/igemm_nchw/JitkcConvIgemmNchw.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestJitkcConvIgemmNchw.cpp
 * @brief Host-only checks of jitkc:conv_igemm_nchw_bwd: the backward-data graphs it accepts, one
 *        refusal per gated field, the kernel matcher against its real jitkc descriptor (the config
 *        fields the descriptor gates, without compiling), the score's order and the engine's
 *        place after the provider's other backward-data engines. The three-bf16 sibling
 *        jitkc:conv_igemm_nchw_bwd_tf32 on gfx1250 (its target of record): the graphs it serves,
 *        one refusal per field its gate adds, its plan (split, then the kernel on the 3K problem)
 *        and its kernel matcher against its descriptor. No device is used.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using jitkc_conv::ConvDirection;

const PackSymbols& igemmNchwPack()
{
    static const PackSymbols s_pack{"jitkc:conv_igemm_nchw_bwd",
                                    "jitkc.conv_igemm_nchw_bwd.graph_match",
                                    "",
                                    "jitkc.conv_igemm_nchw_bwd.kernel_match",
                                    "jitkc.conv_igemm_nchw_bwd.score",
                                    "jitkc.conv_igemm_nchw_bwd.dispatch",
                                    "jitkc_conv.x.uid",
                                    "jitkc_conv.w.uid",
                                    "jitkc_conv.y.uid"};
    return s_pack;
}

/// A ConvTranspose1d-shaped backward data: 1-D, stride 2, k4, padding 1 (stride 2, taps 2).
ConvShape strided1d()
{
    ConvShape shape;
    shape.n = 2;
    shape.c = 32;
    shape.k = 48;
    shape.input = {64};
    shape.filter = {4};
    shape.prePadding = {1};
    shape.postPadding = {1};
    shape.stride = {2};
    shape.dilation = {1};
    return shape;
}

/// The engine's problem of @p shape (backward data), or nullopt when the parse declines it.
std::optional<jitkc_conv::ConvProblem> parse(const ConvGraphSpec& spec)
{
    const GraphFixture fixture(buildGraph(spec));
    return jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::BACKWARD_DATA);
}

bool engineServes(const ConvGraphSpec& spec)
{
    const GraphFixture fixture(buildGraph(spec), gfx950Properties("gfx942"));
    return matchesGraph(igemmNchwPack(), fixture.context()).has_value();
}

// ---------------------------------------------------------------------------
// Accepted graphs
// ---------------------------------------------------------------------------

struct AcceptCase
{
    std::string name;
    ConvShape shape;
};

std::vector<AcceptCase> acceptCases()
{
    std::vector<AcceptCase> cases;
    cases.push_back({"OneDStride2", strided1d()});

    ConvShape twoD;
    twoD.input = {13, 27};
    twoD.filter = {3, 3};
    twoD.prePadding = {1, 1};
    twoD.postPadding = {1, 1};
    twoD.stride = {2, 2};
    cases.push_back({"TwoD3x3Stride2", twoD});

    ConvShape threeD;
    threeD.input = {6, 8, 10};
    threeD.filter = {2, 2, 2};
    threeD.prePadding = {0, 0, 0};
    threeD.postPadding = {0, 0, 0};
    threeD.stride = {2, 2, 2};
    threeD.dilation = {1, 1, 1};
    cases.push_back({"ThreeDFlat2x2x2", threeD});

    ConvShape dilated = strided1d();
    dilated.filter = {3};
    dilated.stride = {1};
    dilated.dilation = {5};
    dilated.prePadding = {5};
    dilated.postPadding = {5};
    cases.push_back({"OneDStride1Dilation5", dilated});

    ConvShape heightDilation;
    heightDilation.input = {9, 40};
    heightDilation.filter = {3, 4};
    heightDilation.prePadding = {2, 1};
    heightDilation.postPadding = {2, 1};
    heightDilation.stride = {1, 2};
    heightDilation.dilation = {2, 1};
    cases.push_back({"HeightDilationAtUnitStride", heightDilation});

    for(const auto dataType : {DataType::HALF, DataType::BFLOAT16})
    {
        ConvShape typed = strided1d();
        typed.dataType = dataType;
        cases.push_back({dataType == DataType::HALF ? "Half" : "BFloat16", typed});
    }
    return cases;
}

class TestJitkcConvIgemmNchwAccepts : public ::testing::TestWithParam<AcceptCase>
{
};

TEST_P(TestJitkcConvIgemmNchwAccepts, ServesThePackedChannelsFirstGraph)
{
    const auto spec = specFor(GetParam().shape, ConvDirection::BACKWARD_DATA);
    const auto problem = parse(spec);
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(jitkc_conv::igemmNchwAdmits(*problem), "");
    EXPECT_TRUE(engineServes(spec));
}

INSTANTIATE_TEST_SUITE_P(,
                         TestJitkcConvIgemmNchwAccepts,
                         ::testing::ValuesIn(acceptCases()),
                         [](const auto& info) { return info.param.name; });

// ---------------------------------------------------------------------------
// One refusal per gated field
// ---------------------------------------------------------------------------

struct RefusalCase
{
    std::string name;
    std::function<void(ConvGraphSpec&)> mutate;
};

/// Rebuilds @p tensor channels-last (the extents unchanged).
void channelsLast(TensorSpec& tensor)
{
    tensor.strides = packedStrides(tensor.dims, true);
}

std::vector<RefusalCase> refusalCases()
{
    return {
        {"Groups",
         [](ConvGraphSpec& s) {
             // c = 32 over two groups of 16 filter channels.
             s.w.dims[1] = 16;
             s.w.strides = packedStrides(s.w.dims, false);
         }},
        {"ConvolutionMode", [](ConvGraphSpec& s) { s.mode = ConvMode::CONVOLUTION; }},
        {"DxChannelsLast", [](ConvGraphSpec& s) { channelsLast(s.x); }},
        {"DyChannelsLast", [](ConvGraphSpec& s) { channelsLast(s.y); }},
        {"FilterChannelsLast", [](ConvGraphSpec& s) { channelsLast(s.w); }},
        {"DxPaddedRow",
         [](ConvGraphSpec& s) {
             // A view: each dx row padded by 3 elements.
             s.x.strides = {s.x.dims[1] * (s.x.dims[2] + 3), s.x.dims[2] + 3, 1};
         }},
        {"DilationAlongAStridedAxis",
         [](ConvGraphSpec& s) {
             s.dilation = {2};
             // Output extent for k4, dilation 2, stride 2, padding 1 of 64: (64 + 2 - 7) / 2 + 1.
             s.y.dims[2] = (64 + 2 - 7) / 2 + 1;
             s.y.strides = packedStrides(s.y.dims, false);
         }},
    };
}

class TestJitkcConvIgemmNchwRefuses : public ::testing::TestWithParam<RefusalCase>
{
};

TEST_P(TestJitkcConvIgemmNchwRefuses, OneField)
{
    auto spec = specFor(strided1d(), ConvDirection::BACKWARD_DATA);
    // The unmutated spec is served, so the mutation alone is what is refused.
    ASSERT_TRUE(engineServes(spec));
    GetParam().mutate(spec);
    const auto problem = parse(spec);
    ASSERT_TRUE(problem.has_value()) << "the shared parse should accept it; the engine refuses";
    EXPECT_NE(jitkc_conv::igemmNchwAdmits(*problem), "");
    EXPECT_FALSE(engineServes(spec));
}

INSTANTIATE_TEST_SUITE_P(,
                         TestJitkcConvIgemmNchwRefuses,
                         ::testing::ValuesIn(refusalCases()),
                         [](const auto& info) { return info.param.name; });

/// Packed channels-first strides for @p extents (n, c, d, h, w), as a resized problem needs.
jitkc_conv::Strides packedOf(const std::array<int64_t, jitkc_conv::TENSOR_DIMS>& extents)
{
    jitkc_conv::Strides strides{};
    int64_t running = 1;
    for(size_t axis = jitkc_conv::TENSOR_DIMS; axis-- > 0;)
    {
        strides.at(axis) = running;
        running *= extents.at(axis);
    }
    return strides;
}

/// @p p with every operand's strides repacked for its (possibly changed) extents, so a size case
/// changes the sizes and nothing else.
jitkc_conv::ConvProblem repacked(jitkc_conv::ConvProblem p)
{
    p.xStrides = packedOf({p.n, p.c, p.in[0], p.in[1], p.in[2]});
    p.yStrides = packedOf({p.n, p.k, p.out[0], p.out[1], p.out[2]});
    p.wStrides = packedOf({p.k, p.c, p.filter[0], p.filter[1], p.filter[2]});
    return p;
}

/// The size gates, on parsed problems (no tensor is allocated): each refusal names its own gate,
/// and the size just under it is served.
TEST(TestJitkcConvIgemmNchwLimits, DeclinesSizesPastTheKernelsIndexWidths)
{
    const auto base = parse(specFor(strided1d(), ConvDirection::BACKWARD_DATA));
    ASSERT_TRUE(base.has_value());
    ASSERT_EQ(jitkc_conv::igemmNchwAdmits(*base), "");
    const std::string bytes = "a dy image or a filter past 2^31 bytes";

    // One dy image of 2^31 bytes (f32): K Z P Q = 2^29.
    auto dyImage = *base;
    dyImage.k = int64_t{1} << 14;
    dyImage.out = {1, 1, int64_t{1} << 15};
    EXPECT_EQ(jitkc_conv::igemmNchwAdmits(repacked(dyImage)), bytes);
    dyImage.out = {1, 1, (int64_t{1} << 15) - 1};
    EXPECT_EQ(jitkc_conv::igemmNchwAdmits(repacked(dyImage)), "");

    // A filter of 2^31 bytes: K C S = 2^29.
    auto filter = *base;
    filter.k = int64_t{1} << 13;
    filter.c = int64_t{1} << 14;
    filter.filter = {1, 1, 4};
    EXPECT_EQ(jitkc_conv::igemmNchwAdmits(repacked(filter)), bytes);
    filter.c = (int64_t{1} << 14) - 1;
    EXPECT_EQ(jitkc_conv::igemmNchwAdmits(repacked(filter)), "");

    // Images times dx rows past 65535.
    auto rows = *base;
    rows.n = 2;
    rows.in = {256, 128, 64};
    EXPECT_EQ(jitkc_conv::igemmNchwAdmits(repacked(rows)),
              "images times dx rows past the grid's third axis");
    rows.in = {255, 128, 64};
    EXPECT_EQ(jitkc_conv::igemmNchwAdmits(repacked(rows)), "");

    // An extent past 32 bits.
    auto wide = *base;
    wide.in = {1, 1, int64_t{1} << 31};
    EXPECT_EQ(jitkc_conv::igemmNchwAdmits(repacked(wide)),
              "an extent, padding, stride or dilation past 32 bits");
}

TEST(TestJitkcConvIgemmNchwDirection, ServesOnlyBackwardData)
{
    for(const auto direction : {ConvDirection::FORWARD, ConvDirection::BACKWARD_WEIGHTS})
    {
        const GraphFixture fixture(buildGraph(specFor(strided1d(), direction)),
                                   gfx950Properties("gfx942"));
        EXPECT_FALSE(matchesGraph(igemmNchwPack(), fixture.context()).has_value());
    }
}

// ---------------------------------------------------------------------------
// The kernel matcher against the real descriptor (no compile)
// ---------------------------------------------------------------------------

std::filesystem::path descriptorDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                      / "igemm_nchw" / "kernels" / "conv_igemm_nchw_bwd";
    if(std::filesystem::is_regular_file(directory / "conv_igemm_nchw_bwd.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

struct Vector
{
    std::string dtype = "f32";
    int64_t mma = 16;
    int64_t stride = 2;
    int64_t taps = 2;
    int64_t flat = 0;
    int64_t hdil = 1;
    int64_t vec = 4;
    int64_t tile = 640162121; // 64 x 16, waves 2 x 1 x 2, one k-step unit
};

hipdnn_plugin_sdk::ingestor::KernelDefinition kernelOf(const Vector& v)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = "conv_igemm_nchw_bwd.test";
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = "conv_igemm_nchw_bwd.jitkcd.json";
    kernel.metadata = {{"dtype", v.dtype},
                       {"mma", v.mma},
                       {"stride", v.stride},
                       {"taps", v.taps},
                       {"flat", v.flat},
                       {"hdil", v.hdil},
                       {"vec", v.vec},
                       {"tile", v.tile}};
    kernel.originDirectory = descriptorDirectory();
    kernel.treeRoot = kernel.originDirectory.parent_path();
    return kernel;
}

bool kernelServes(const ConvShape& shape, const std::string& arch, const Vector& v)
{
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_DATA)),
                               gfx950Properties(arch));
    const auto bound = matchesGraph(igemmNchwPack(), fixture.context());
    return bound.has_value()
           && matchesKernel(igemmNchwPack(), fixture.context(), kernelOf(v), *bound);
}

class TestJitkcConvIgemmNchwKernel : public ::testing::Test
{
protected:
    void SetUp() override
    {
        if(descriptorDirectory().empty())
        {
            GTEST_SKIP() << "the jitkc source tree is not beside this binary";
        }
    }
};

TEST_F(TestJitkcConvIgemmNchwKernel, AdmitsAConfigOfTheProblemsClass)
{
    EXPECT_TRUE(kernelServes(strided1d(), "gfx942", Vector{}));
    Vector fma;
    fma.mma = 0;
    fma.tile = 640320201; // 64 x 32, 16 x 16 threads, one stage
    EXPECT_TRUE(kernelServes(strided1d(), "gfx942", fma));
    EXPECT_TRUE(kernelServes(strided1d(), "gfx1201", fma));
}

TEST_F(TestJitkcConvIgemmNchwKernel, RefusesEachConfigFieldThatDoesNotFit)
{
    const auto refuse = [](const std::string& what,
                           const ConvShape& shape,
                           const std::string& arch,
                           const std::function<void(Vector&)>& mutate) {
        Vector v;
        mutate(v);
        EXPECT_FALSE(kernelServes(shape, arch, v)) << what;
    };
    refuse("another dtype", strided1d(), "gfx942", [](Vector& v) {
        v.dtype = "f16";
        v.vec = 8;
    });
    refuse("another width stride", strided1d(), "gfx942", [](Vector& v) { v.stride = 4; });
    refuse("taps not ceil(S / stride)", strided1d(), "gfx942", [](Vector& v) { v.taps = 1; });
    refuse("flat on a padded problem", strided1d(), "gfx942", [](Vector& v) {
        v.taps = 1;
        v.flat = 1;
    });
    refuse("no MFMA on an RDNA target", strided1d(), "gfx1201", [](Vector&) {});
    refuse("no f32 WMMA", strided1d(), "gfx1201", [](Vector& v) { v.tile = 640322121; });
    refuse("a 32x32 atom with a 16-row tile", strided1d(), "gfx942", [](Vector& v) { v.mma = 32; });
    refuse("a matrix-core tile for the FMA kernel", strided1d(), "gfx942", [](Vector& v) {
        v.mma = 0;
    });
    refuse("a vector that is not 16 bytes", strided1d(), "gfx942", [](Vector& v) { v.vec = 8; });
    ConvShape dilated = strided1d();
    dilated.filter = {3};
    dilated.stride = {1};
    dilated.dilation = {5};
    dilated.prePadding = {5};
    dilated.postPadding = {5};
    Vector reach;
    reach.stride = 1;
    reach.taps = 3;
    reach.tile = 640322211;
    reach.hdil = 5;
    EXPECT_TRUE(kernelServes(dilated, "gfx942", reach));
    reach.hdil = 1;
    EXPECT_FALSE(kernelServes(dilated, "gfx942", reach)) << "the unit-dilation halo";
}

TEST_F(TestJitkcConvIgemmNchwKernel, DeclinesAGridPastOneDispatch)
{
    // A dispatch addresses 2^32 - 1 work items along x. 32 phase indices of 256 threads at
    // stride 2: 64 dx elements a block, 4 work items a dx element; the dy image stays under
    // 2^31 bytes either way.
    ConvShape row = strided1d();
    row.n = 1;
    row.k = 1;
    row.dataType = DataType::HALF;
    Vector v;
    v.dtype = "f16";
    v.vec = 8;
    v.tile = 320321221;
    row.input = {(int64_t{1} << 30) - 64}; // 2^24 - 1 blocks: 2^32 - 256 work items
    EXPECT_TRUE(kernelServes(row, "gfx942", v));
    row.input = {(int64_t{1} << 30) + 1024}; // 2^24 + 16 blocks
    EXPECT_FALSE(kernelServes(row, "gfx942", v));
}

TEST_F(TestJitkcConvIgemmNchwKernel, ServesAFlatProblemOnlyWithAFlatConfigOfItsTaps)
{
    ConvShape flat;
    flat.n = 2;
    flat.c = 32;
    flat.k = 32;
    flat.input = {8, 12};
    flat.filter = {2, 2};
    flat.prePadding = {0, 0};
    flat.postPadding = {0, 0};
    flat.stride = {2, 2};
    Vector v;
    v.taps = 1;
    v.flat = 2;
    v.tile = 640642121;
    EXPECT_TRUE(kernelServes(flat, "gfx942", v));
    v.flat = 1;
    EXPECT_FALSE(kernelServes(flat, "gfx942", v))
        << "flat 1 computes one phase of a two-tap filter";
    v.flat = 0;
    EXPECT_TRUE(kernelServes(flat, "gfx942", v)) << "per-row configs serve flat problems too";
}

// ---------------------------------------------------------------------------
// Score and order
// ---------------------------------------------------------------------------

TEST(TestJitkcConvIgemmNchwScore, PrefersMatrixCoresThenFlatThenTheLeastWaste)
{
    const auto problem = parse(specFor(strided1d(), ConvDirection::BACKWARD_DATA));
    ASSERT_TRUE(problem.has_value());
    const Vector mma;
    Vector fma;
    fma.mma = 0;
    fma.tile = 640320201;
    EXPECT_GT(jitkc_conv::igemmNchwScore(*problem, kernelOf(mma)),
              jitkc_conv::igemmNchwScore(*problem, kernelOf(fma)));
    Vector flat = mma;
    flat.flat = 2;
    EXPECT_GT(jitkc_conv::igemmNchwScore(*problem, kernelOf(flat)),
              jitkc_conv::igemmNchwScore(*problem, kernelOf(mma)));
    // C = 32: a 32-channel tile wastes none, a 128-channel tile three quarters.
    Vector narrow = mma;
    narrow.tile = 640322121;
    Vector wide = mma;
    wide.tile = 1281282211;
    EXPECT_GT(jitkc_conv::igemmNchwScore(*problem, kernelOf(narrow)),
              jitkc_conv::igemmNchwScore(*problem, kernelOf(wide)));
    EXPECT_EQ(jitkc_conv::igemmNchwTileOf(1281282211).bmq, 128);
    EXPECT_EQ(jitkc_conv::igemmNchwTileOf(1281282211).bn, 128);
    EXPECT_EQ(jitkc_conv::igemmNchwTileOf(640160101).bn, 16);
}

std::ptrdiff_t position(const std::vector<int64_t>& ids, int64_t id)
{
    return std::find(ids.begin(), ids.end(), id) - ids.begin();
}

TEST(TestJitkcConvIgemmNchwOrder, RanksAfterTheOtherBackwardDataEnginesAndBeforeTheNaiveFloor)
{
    const auto port = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_igemm_nchw_bwd");
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_bwd");
    const auto gfx950 = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx950ConvDgradAot");
    const auto gfx1250
        = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx1250ConvDgradAot");
    std::vector<int64_t> ids{naive, port, 0x41, gfx1250, 0x42, gfx950};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, gfx950), position(ids, port));
    EXPECT_LT(position(ids, gfx1250), position(ids, port));
    EXPECT_LT(position(ids, port), position(ids, naive));
}

// ---------------------------------------------------------------------------
// The three-bf16 (TF32) sibling, on gfx1250
// ---------------------------------------------------------------------------

const PackSymbols& igemmNchwTf32Pack()
{
    static const PackSymbols s_pack{"jitkc:conv_igemm_nchw_bwd_tf32",
                                    "jitkc.conv_igemm_nchw_bwd_tf32.graph_match",
                                    "",
                                    "jitkc.conv_igemm_nchw_bwd_tf32.kernel_match",
                                    "jitkc.conv_igemm_nchw_bwd_tf32.score",
                                    "jitkc.conv_igemm_nchw_bwd_tf32.dispatch",
                                    "jitkc_conv.x.uid",
                                    "jitkc_conv.w.uid",
                                    "jitkc_conv.y.uid"};
    return s_pack;
}

/// A wave32 device of @p arch (gfx1250 by default).
hipdnn_plugin_sdk::ingestor::DeviceProperties wave32Properties(std::string arch = "gfx1250")
{
    auto properties = gfx950Properties(std::move(arch));
    properties.warpSize = 32;
    return properties;
}

/// A 3x3x3 stride-2 3-D backward data with padding 1 (stride 2, taps 2): the class the sibling
/// serves.
ConvShape strided3d()
{
    ConvShape shape;
    shape.n = 2;
    shape.c = 32;
    shape.k = 48;
    shape.input = {7, 9, 11};
    shape.filter = {3, 3, 3};
    shape.prePadding = {1, 1, 1};
    shape.postPadding = {1, 1, 1};
    shape.stride = {2, 2, 2};
    shape.dilation = {1, 1, 1};
    return shape;
}

bool tf32Serves(const ConvShape& shape,
                const hipdnn_plugin_sdk::ingestor::DeviceProperties& device = wave32Properties())
{
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_DATA)), device);
    return matchesGraph(igemmNchwTf32Pack(), fixture.context()).has_value();
}

TEST(TestJitkcConvIgemmNchwTf32, ServesFp32StridedThreeDOnTheWave32WmmaTargets)
{
    const auto problem = parse(specFor(strided3d(), ConvDirection::BACKWARD_DATA));
    ASSERT_TRUE(problem.has_value());
    EXPECT_EQ(jitkc_conv::igemmNchwTf32Admits(*problem, "gfx1250"), "");
    EXPECT_EQ(jitkc_conv::igemmNchwTf32Admits(*problem, "gfx1250:xnack-"), "");
    for(const char* arch : {"gfx1250", "gfx1201", "gfx1100"})
    {
        EXPECT_TRUE(tf32Serves(strided3d(), wave32Properties(arch))) << arch;
    }
    ConvShape fourTaps = strided3d();
    fourTaps.filter = {3, 3, 4};
    EXPECT_TRUE(tf32Serves(fourTaps)) << "27 or more filter taps";
}

/// Each field the sibling's gate adds to the exact engine's, refused alone (the unmutated graph
/// is served), plus one of the exact engine's own gates.
TEST(TestJitkcConvIgemmNchwTf32, RefusesEachFieldItsGateAdds)
{
    ASSERT_TRUE(tf32Serves(strided3d()));
    ConvShape half = strided3d();
    half.dataType = DataType::HALF;
    EXPECT_FALSE(tf32Serves(half)) << "fp16 graph";
    EXPECT_TRUE(engineServes(specFor(half, ConvDirection::BACKWARD_DATA)))
        << "the exact engine serves it";
    EXPECT_FALSE(tf32Serves(strided3d(), gfx950Properties("gfx942"))) << "an MFMA target";
    EXPECT_FALSE(tf32Serves(strided3d(), gfx950Properties("gfx950"))) << "an MFMA target";
    ConvShape twoD;
    twoD.n = 2;
    twoD.c = 32;
    twoD.k = 48;
    twoD.input = {13, 27};
    twoD.filter = {3, 3};
    twoD.prePadding = {1, 1};
    twoD.postPadding = {1, 1};
    twoD.stride = {2, 2};
    twoD.dilation = {1, 1};
    EXPECT_FALSE(tf32Serves(twoD)) << "2-D";
    for(size_t axis = 0; axis < 3; ++axis)
    {
        ConvShape unitStride = strided3d();
        unitStride.stride.at(axis) = 1;
        EXPECT_FALSE(tf32Serves(unitStride)) << "stride 1 along axis " << axis;
    }
    ConvShape fewTaps = strided3d();
    fewTaps.filter = {2, 3, 4};
    EXPECT_FALSE(tf32Serves(fewTaps)) << "24 filter taps";
    auto channelsLastDx = specFor(strided3d(), ConvDirection::BACKWARD_DATA);
    channelsLast(channelsLastDx.x);
    const GraphFixture fixture(buildGraph(channelsLastDx), wave32Properties());
    EXPECT_FALSE(matchesGraph(igemmNchwTf32Pack(), fixture.context()).has_value())
        << "the exact engine's layout gate";
}

TEST(TestJitkcConvIgemmNchwTf32, PlansTheSplitThenTheKernelOnTheTripledProblem)
{
    const auto problem = parse(specFor(strided3d(), ConvDirection::BACKWARD_DATA));
    ASSERT_TRUE(problem.has_value());
    const auto plan = jitkc_conv::igemmNchwTf32Plan(*problem);
    EXPECT_EQ(jitkc_conv::checkPlan(plan, int64_t{1} << 30), "");
    const int64_t n = 2;
    const int64_t c = 32;
    const int64_t k = 48;
    const int64_t dyPlane = 4 * 5 * 6; // (7 + 2 - 3) / 2 + 1 and so on
    ASSERT_EQ(problem->out[0] * problem->out[1] * problem->out[2], dyPlane);
    ASSERT_EQ(plan.workspace.size(), 2U);
    EXPECT_EQ(plan.workspace[0].name, "ysplit");
    EXPECT_EQ(plan.workspace[0].bytes, n * 3 * k * dyPlane * 2);
    EXPECT_EQ(plan.workspace[1].name, "wsplit");
    EXPECT_EQ(plan.workspace[1].bytes, 3 * k * c * 27 * 2);
    ASSERT_EQ(plan.launches.size(), 2U);
    const auto intOf = [](const jitkc_conv::ConvLaunch& launch, const std::string& name) {
        for(const auto& [key, value] : launch.ints)
        {
            if(key == name)
            {
                return value;
            }
        }
        return int64_t{-1};
    };
    const auto bindingOf = [](const jitkc_conv::ConvLaunch& launch, const std::string& name) {
        for(const auto& binding : launch.pointers)
        {
            if(binding.param == name)
            {
                return binding;
            }
        }
        return jitkc_conv::PointerBinding{};
    };
    // The split: dy [hi | hi' | lo] (pattern 24) and the filter [hi | lo | hi'] (pattern 36) along K.
    const auto& split = plan.launches[0];
    EXPECT_EQ(split.auxiliary, "conv_tf32_split");
    EXPECT_EQ(intOf(split, "a_pattern"), 24);
    EXPECT_EQ(intOf(split, "b_pattern"), 36);
    EXPECT_EQ(intOf(split, "a_outer"), n);
    EXPECT_EQ(intOf(split, "a_groups"), 1);
    EXPECT_EQ(intOf(split, "a_cg"), k);
    EXPECT_EQ(intOf(split, "a_inner"), dyPlane);
    EXPECT_EQ(intOf(split, "b_outer"), 1);
    EXPECT_EQ(intOf(split, "b_cg"), k);
    EXPECT_EQ(intOf(split, "b_inner"), c * 27);
    EXPECT_EQ(bindingOf(split, "a_src").operand, jitkc_conv::ConvOperand::Y);
    EXPECT_TRUE(bindingOf(split, "a_src").region.empty());
    EXPECT_EQ(bindingOf(split, "a_dst").region, "ysplit");
    EXPECT_EQ(bindingOf(split, "b_src").operand, jitkc_conv::ConvOperand::W);
    EXPECT_TRUE(bindingOf(split, "b_src").region.empty());
    EXPECT_EQ(bindingOf(split, "b_dst").region, "wsplit");
    // The kernel: 3K reduction channels on the packed splits, dx the graph's.
    const auto& kernel = plan.launches[1];
    EXPECT_TRUE(kernel.auxiliary.empty());
    EXPECT_EQ(intOf(kernel, "K"), 3 * k);
    EXPECT_EQ(intOf(kernel, "y_sn"), 3 * k * dyPlane);
    EXPECT_EQ(intOf(kernel, "y_sk"), dyPlane);
    EXPECT_EQ(intOf(kernel, "w_sk"), c * 27);
    EXPECT_EQ(intOf(kernel, "w_sw"), 1);
    EXPECT_EQ(bindingOf(kernel, "x").operand, jitkc_conv::ConvOperand::X);
    EXPECT_TRUE(bindingOf(kernel, "x").region.empty());
    EXPECT_EQ(bindingOf(kernel, "w").region, "wsplit");
    EXPECT_EQ(bindingOf(kernel, "y").region, "ysplit");
}

/// A UKD of the sibling's descriptor (math bf16x3), naming its auxiliary as `jitkc hipdnn` does.
hipdnn_plugin_sdk::ingestor::KernelDefinition tf32KernelOf(const Vector& v)
{
    auto kernel = kernelOf(v);
    kernel.name = "conv_igemm_nchw_bwd_tf32.test";
    kernel.source.sourceFile = "conv_igemm_nchw_bwd_tf32.jitkcd.json";
    kernel.metadata["math"] = std::string("bf16x3");
    kernel.metadata[jitkc_conv::AUXILIARIES_FIELD] = std::string(
        R"({"conv_tf32_split":"../../../common/kernels/conv_tf32_split/conv_tf32_split.jitkcd.json"})");
    kernel.treeRoot = jitkc_conv_tree_test::convTreeRoot(kernel.originDirectory);
    return kernel;
}

/// The original's gfx1250 f32x3 config `64x32x32.w2x2x2.v8.s2t2` (and its other stride-2 two-tap
/// one, 128x32 on 4 x 1 x 2 waves).
Vector tf32Vector(int64_t tile = 640322221)
{
    Vector v;
    v.dtype = "f32";
    v.mma = 16;
    v.stride = 2;
    v.taps = 2;
    v.vec = 8;
    v.tile = tile;
    return v;
}

bool tf32KernelServes(const ConvShape& shape,
                      const Vector& v,
                      const hipdnn_plugin_sdk::ingestor::DeviceProperties& device
                      = wave32Properties())
{
    const GraphFixture fixture(buildGraph(specFor(shape, ConvDirection::BACKWARD_DATA)), device);
    const auto bound = matchesGraph(igemmNchwTf32Pack(), fixture.context());
    return bound.has_value()
           && matchesKernel(igemmNchwTf32Pack(), fixture.context(), tf32KernelOf(v), *bound);
}

TEST_F(TestJitkcConvIgemmNchwKernel, Tf32AdmitsTheOriginalsGfx1250ConfigsAndNothingElse)
{
    EXPECT_TRUE(tf32KernelServes(strided3d(), tf32Vector()));
    EXPECT_TRUE(tf32KernelServes(strided3d(), tf32Vector(1280324121)));
    EXPECT_TRUE(tf32KernelServes(strided3d(), tf32Vector(), wave32Properties("gfx1201")));
    // 32 x 32 on 2 x 1 x 2 waves: the original's MFMA list has it, its WMMA list does not.
    EXPECT_FALSE(tf32KernelServes(strided3d(), tf32Vector(320322121)));
    Vector f16 = tf32Vector();
    f16.dtype = "f16";
    EXPECT_FALSE(tf32KernelServes(strided3d(), f16)) << "the graph's dtype is f32";
    Vector stride4 = tf32Vector(640162141);
    stride4.stride = 4;
    EXPECT_FALSE(tf32KernelServes(strided3d(), stride4)) << "another width stride";
    Vector fma = tf32Vector(640320201);
    fma.mma = 0;
    EXPECT_FALSE(tf32KernelServes(strided3d(), fma)) << "no FMA form";
}

/// The tripled problem's 32-bit gate: one split dy image (3K Z P Q bf16, 1.5 times the f32 dy
/// image's bytes) within 2^31 bytes, which the exact engine's f32 gate alone does not imply.
TEST_F(TestJitkcConvIgemmNchwKernel, Tf32DeclinesASplitDyImagePast2GiB)
{
    auto device = wave32Properties();
    device.totalGlobalMem = size_t{64} << 30; // a workspace cap of 16 GiB
    ConvShape deep = strided3d();
    deep.n = 1;
    deep.k = 2048;
    // dy 42 x 64 x 64: the split image 6 x 2048 x 172032 bytes = 2^31 - 33554432.
    deep.input = {83, 127, 127};
    EXPECT_TRUE(tf32KernelServes(deep, tf32Vector(), device));
    // dy 63 x 64 x 64: the f32 image 2113929216 bytes (served by the exact engine), the split
    // 3170893824.
    deep.input = {125, 127, 127};
    EXPECT_TRUE(tf32Serves(deep, device)) << "the graph gate is the exact engine's";
    EXPECT_FALSE(tf32KernelServes(deep, tf32Vector(), device));
}

// ---------------------------------------------------------------------------
// The descriptors' filter-layout applicability, under the names the provider binds
// ---------------------------------------------------------------------------

/// The verdict of every launch's descriptor (checkPlanLaunches, as kernel matching runs it) on
/// strided3d's packed problem, the plan's kernel launch given @p name = @p value on top: empty when
/// every launch accepts. The graph gate never sees the value, so only the descriptor can refuse it;
/// jitkc skips an applicability entry naming a param the args leave out, so an entry whose names
/// the provider does not bind accepts everything.
std::string filterStrideVerdict(bool tf32, const std::string& name, std::optional<int64_t> value)
{
    const GraphFixture fixture(buildGraph(specFor(strided3d(), ConvDirection::BACKWARD_DATA)),
                               tf32 ? wave32Properties() : gfx950Properties("gfx942"));
    const auto problem
        = jitkc_conv::parseConvProblem(fixture.context(), ConvDirection::BACKWARD_DATA);
    if(!problem.has_value())
    {
        return "no problem";
    }
    auto plan = tf32 ? jitkc_conv::igemmNchwTf32Plan(*problem) : jitkc_conv::singleLaunchPlan();
    if(value.has_value())
    {
        plan.launches.back().ints.emplace_back(name, *value);
    }
    const auto kernel = tf32 ? tf32KernelOf(tf32Vector()) : kernelOf(Vector{});
    return jitkc_conv::checkPlanLaunches(fixture.context(), kernel, *problem, plan);
}

/// Each filter stride off its packed channels-first value, alone: both descriptors refuse it.
/// strided3d's filter (and the sibling's split of it) is K x 32 x 3 x 3 x 3, packed strides
/// (864, 27, 9, 3, 1).
TEST_F(TestJitkcConvIgemmNchwKernel, DescriptorsRefuseEachFilterStrideOffPacked)
{
    const std::array<std::pair<const char*, int64_t>, 5> mutations{
        {{"w_sw", 2}, {"w_sh", 4}, {"w_sd", 10}, {"w_sc", 28}, {"w_sk", 865}}};
    for(const bool tf32 : {false, true})
    {
        SCOPED_TRACE(tf32 ? "conv_igemm_nchw_bwd_tf32" : "conv_igemm_nchw_bwd");
        ASSERT_EQ(filterStrideVerdict(tf32, "", std::nullopt), "");
        for(const auto& [name, value] : mutations)
        {
            EXPECT_NE(filterStrideVerdict(tf32, name, value), "") << name << " = " << value;
        }
    }
}

TEST(TestJitkcConvIgemmNchwTf32, RanksAfterTheOtherBackwardDataEngines)
{
    const auto port = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_igemm_nchw_bwd_tf32");
    const auto gfx1250
        = hipdnn_data_sdk::utilities::engineNameToId("hipkernel:Gfx1250ConvDgradAot");
    const auto naive = hipdnn_data_sdk::utilities::engineNameToId("jitkc:conv_naive_bwd");
    std::vector<int64_t> ids{naive, port, 0x41, gfx1250, 0x42};
    hip_kernel_provider::core::applyEngineOrderRules(ids);
    EXPECT_LT(position(ids, gfx1250), position(ids, port));
    EXPECT_LT(position(ids, port), position(ids, naive));
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
