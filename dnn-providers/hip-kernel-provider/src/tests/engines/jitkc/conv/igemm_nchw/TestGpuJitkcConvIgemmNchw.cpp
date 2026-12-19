// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <nlohmann/json.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvSiblingTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvIgemmNchw.cpp
 * @brief jitkc:conv_igemm_nchw_bwd on the device, through the engine's own graph match, kernel
 *        match, score, prepare (a JIT compile of the jitkc descriptor in the jitkc source tree) and
 *        launch, against hipDNN's CPU reference backward data, in f32, f16 and bf16. Per case and
 *        dtype it runs the best-scored admitted config and the best-scored FMA config; each run is
 *        relaunched and must reproduce its bits. (Every config of the catalog runs in the jitkc
 *        kernel-tree test, test_conv_igemm_nchw_bwd.) The three-bf16 sibling
 *        jitkc:conv_igemm_nchw_bwd_tf32 runs on an f32 3-D stride-2 3x3x3 graph, the class it
 *        admits, on the wave32 WMMA targets (it admits nothing on the MFMA targets).
 *
 * The JIT compile runs in jitkc-worker. When the worker is not where the client looks (beside
 * the provider plugin, which a unit-test binary is not), the cases skip unless
 * JITKC_WORKER_PATH is set; with it set, a failed compile fails the case.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv::ConvDirection;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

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

/// The descriptor's knob domains, read from the descriptor file (every knob lists its `values`);
/// an empty object when the file is missing or malformed.
nlohmann::json knobDomains()
{
    nlohmann::json domains = nlohmann::json::object();
    std::ifstream file(descriptorDirectory() / "conv_igemm_nchw_bwd.jitkcd.json");
    const auto descriptor = nlohmann::json::parse(file, nullptr, false);
    if(descriptor.is_discarded() || !descriptor.contains("knobs"))
    {
        return domains;
    }
    for(const auto& knob : descriptor["knobs"])
    {
        domains[knob["name"].get<std::string>()] = knob.value("values", nlohmann::json::array());
    }
    return domains;
}

hipdnn_plugin_sdk::ingestor::KernelDefinition kernelOf(const nlohmann::json& knobs)
{
    hipdnn_plugin_sdk::ingestor::KernelDefinition kernel;
    kernel.name = "conv_igemm_nchw_bwd." + knobs.dump();
    kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
    kernel.source.sourceFile = "conv_igemm_nchw_bwd.jitkcd.json";
    for(const auto& [name, value] : knobs.items())
    {
        if(value.is_string())
        {
            kernel.metadata[name] = value.get<std::string>();
        }
        else
        {
            kernel.metadata[name] = value.get<int64_t>();
        }
    }
    kernel.originDirectory = descriptorDirectory();
    kernel.treeRoot = kernel.originDirectory.parent_path();
    return kernel;
}

struct DeviceCase
{
    std::string name;
    ConvShape shape;
};

ConvShape line(int64_t w, int64_t s, int64_t stride, int64_t pad, int64_t dil)
{
    ConvShape shape;
    shape.n = 2;
    shape.c = 40;
    shape.k = 36;
    shape.input = {w};
    shape.filter = {s};
    shape.prePadding = {pad};
    shape.postPadding = {pad};
    shape.stride = {stride};
    shape.dilation = {dil};
    return shape;
}

std::vector<DeviceCase> deviceCases()
{
    std::vector<DeviceCase> cases;
    cases.push_back({"ConvTranspose1dK4S2", line(130, 4, 2, 1, 1)});
    cases.push_back({"ConvTranspose1dK16S8", line(256, 16, 8, 4, 1)});
    cases.push_back({"Stride1K3Dilation3", line(97, 3, 1, 3, 3)});
    cases.push_back({"Stride4K5", line(203, 5, 4, 1, 1)});

    ConvShape rows;
    rows.input = {13, 27};
    rows.filter = {3, 3};
    rows.prePadding = {1, 1};
    rows.postPadding = {1, 1};
    rows.stride = {2, 2};
    rows.c = 24;
    rows.k = 40;
    cases.push_back({"TwoD3x3Stride2", rows});

    ConvShape pointwise;
    pointwise.input = {14, 18};
    pointwise.filter = {1, 1};
    pointwise.prePadding = {0, 0};
    pointwise.postPadding = {0, 0};
    pointwise.stride = {2, 2};
    pointwise.c = 40;
    pointwise.k = 32;
    cases.push_back({"Flat1x1Stride2", pointwise});

    ConvShape cube;
    cube.input = {6, 8, 10};
    cube.filter = {2, 2, 2};
    cube.prePadding = {0, 0, 0};
    cube.postPadding = {0, 0, 0};
    cube.stride = {2, 2, 2};
    cube.dilation = {1, 1, 1};
    cube.c = 24;
    cube.k = 32;
    cases.push_back({"Flat2x2x2Stride2", cube});
    return cases;
}

template <typename T>
DataType dataTypeOf()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return DataType::FLOAT;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return DataType::HALF;
    }
    else
    {
        return DataType::BFLOAT16;
    }
}

template <typename T>
float storageEpsilon()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return 1.2e-7f;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return 9.8e-4f;
    }
    else
    {
        return 7.9e-3f;
    }
}

/// The best-scored admitted config and the best-scored admitted FMA config of the case (one entry
/// when they coincide).
std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition>
    pickConfigs(const GraphFixture& fixture,
                const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
                const ConvShape& shape,
                const std::string& dtype)
{
    static const nlohmann::json s_domains = knobDomains();
    for(const char* knob : {"mma", "tile", "vec", "flat", "hdil"})
    {
        if(!s_domains.contains(knob))
        {
            ADD_FAILURE() << "the descriptor's knob domains lack '" << knob << "'";
            return {};
        }
    }
    const int64_t stride = shape.stride.back();
    const int64_t taps = (shape.filter.back() + stride - 1) / stride;
    std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition> best;
    std::optional<hipdnn_plugin_sdk::ingestor::KernelDefinition> bestFma;
    double bestScore = -1;
    double bestFmaScore = -1;
    for(const auto& mma : s_domains["mma"])
    {
        for(const auto& tile : s_domains["tile"])
        {
            for(const auto& vec : s_domains["vec"])
            {
                for(const auto& flat : s_domains["flat"])
                {
                    for(const auto& hdil : s_domains["hdil"])
                    {
                        const nlohmann::json knobs = {{"dtype", dtype},
                                                      {"mma", mma},
                                                      {"stride", stride},
                                                      {"taps", taps},
                                                      {"flat", flat},
                                                      {"hdil", hdil},
                                                      {"vec", vec},
                                                      {"tile", tile}};
                        const auto kernel = kernelOf(knobs);
                        if(!matchesKernel(igemmNchwPack(), fixture.context(), kernel, bound))
                        {
                            continue;
                        }
                        const double score
                            = scoreKernel(igemmNchwPack(), fixture.context(), kernel, bound);
                        if(score > bestScore)
                        {
                            bestScore = score;
                            best = kernel;
                        }
                        if(mma.get<int64_t>() == 0 && score > bestFmaScore)
                        {
                            bestFmaScore = score;
                            bestFma = kernel;
                        }
                    }
                }
            }
        }
    }
    std::vector<hipdnn_plugin_sdk::ingestor::KernelDefinition> out;
    if(best.has_value())
    {
        out.push_back(*best);
    }
    if(bestFma.has_value() && (!best.has_value() || bestFma->name != best->name))
    {
        out.push_back(*bestFma);
    }
    return out;
}

template <typename T>
void runCase(ConvShape shape)
{
    if(descriptorDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    shape.dataType = dataTypeOf<T>();
    const auto spec = specFor(shape, ConvDirection::BACKWARD_DATA);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto bound = matchesGraph(igemmNchwPack(), fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the engine refused a case it should serve";
    const auto configs = pickConfigs(
        fixture, *bound, shape, std::string(jitkc_conv::jitkcDataTypeName(shape.dataType)));
    ASSERT_FALSE(configs.empty()) << "no config admits the case";

    Tensor<T> dx(spec.x.dims, spec.x.strides);
    Tensor<T> w(spec.w.dims, spec.w.strides);
    Tensor<T> dy(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 1234;
    dy.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    Tensor<T> reference(dx.dims(), dx.strides());
    CpuFpReferenceConvolution::dgrad(
        reference, w, dy, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);

    int64_t taps = 1;
    for(const auto f : shape.filter)
    {
        taps *= f;
    }
    const float accumulationBound = 1e-6f * static_cast<float>(shape.k * taps);
    const auto& handler = dispatchHandler(igemmNchwPack());
    for(const auto& kernel : configs)
    {
        SCOPED_TRACE(kernel.name);
        std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
        try
        {
            prepared = handler.prepare(fixture.context(), *bound, kernel);
        }
        catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
        {
            if(e.getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
               && std::getenv("JITKC_WORKER_PATH") == nullptr)
            {
                GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH): " << e.what();
            }
            FAIL() << "prepare: " << e.what();
        }
        ASSERT_NE(prepared, nullptr);
        EXPECT_EQ(handler.workspaceBytes(fixture.context(), *bound, kernel), 0u);

        dx.fillWithSentinelValue();
        const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
            hipdnnPluginDeviceBuffer_t{X_UID, dx.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{Y_UID, dy.rawDeviceData()}};
        const Handle handle;
        const auto launch = [&] {
            handler.launch(
                handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr);
        };
        launch();
        ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
        EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
            launch, handle.getStream(), dx, nullptr, 0));
        dx.markDeviceModified();

        const auto* actual = static_cast<const T*>(dx.rawHostData());
        const auto* expected = static_cast<const T*>(reference.rawHostData());
        int64_t mismatches = 0;
        const auto count = static_cast<size_t>(dx.elementCount());
        for(size_t i = 0; i < count; ++i)
        {
            const auto got = static_cast<float>(actual[i]);
            const auto want = static_cast<float>(expected[i]);
            const float tolerance
                = accumulationBound + 2.0f * storageEpsilon<T>() * (std::fabs(want) + 1e-3f);
            if(!(std::fabs(got - want) <= tolerance) && ++mismatches <= 5)
            {
                ADD_FAILURE() << "at linear index " << i << ": got " << got << ", want " << want
                              << ", tolerance " << tolerance;
            }
        }
        EXPECT_EQ(mismatches, 0);
    }
}

class TestGpuJitkcConvIgemmNchw : public ::testing::TestWithParam<DeviceCase>
{
};

TEST_P(TestGpuJitkcConvIgemmNchw, Float)
{
    SKIP_IF_NO_DEVICES();
    runCase<float>(GetParam().shape);
}

TEST_P(TestGpuJitkcConvIgemmNchw, Half)
{
    SKIP_IF_NO_DEVICES();
    runCase<Half>(GetParam().shape);
}

TEST_P(TestGpuJitkcConvIgemmNchw, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCase<BFloat16>(GetParam().shape);
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvIgemmNchw,
                         ::testing::ValuesIn(deviceCases()),
                         [](const auto& info) { return info.param.name; });

/// jitkc:conv_igemm_nchw_bwd_tf32: f32 backward data, 3-D, stride 2 along every axis, 27 taps,
/// channels-first. Its descriptor has no catalog: the knob vectors of the graph's stride and taps
/// a dimension run, best-scored first. Three-bf16: about 2^-16 relative a product apart from fp32.
TEST(TestGpuJitkcConvIgemmNchwTf32, BackwardThreeBf16)
{
    SKIP_IF_NO_DEVICES();
    jitkc_conv_sibling_test::SiblingCase c;
    c.family = "igemm_nchw";
    c.kernelDirectory = "conv_igemm_nchw_bwd";
    c.name = "conv_igemm_nchw_bwd_tf32";
    c.direction = ConvDirection::BACKWARD_DATA;
    c.shape.n = 2;
    c.shape.c = 32;
    c.shape.k = 48;
    c.shape.input = {7, 9, 11};
    c.shape.filter = {3, 3, 3};
    c.shape.prePadding = {1, 1, 1};
    c.shape.postPadding = {1, 1, 1};
    c.shape.stride = {2, 2, 2};
    c.shape.dilation = {1, 1, 1};
    c.fixed = {{"stride", 2}, {"taps", 2}};
    c.perTerm = 3e-5f;
    c.mustRunOn = {"gfx11", "gfx12"};
    jitkc_conv_sibling_test::runSibling(c);
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
