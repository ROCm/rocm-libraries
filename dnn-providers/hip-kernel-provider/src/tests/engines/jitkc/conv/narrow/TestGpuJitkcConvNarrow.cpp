// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvNarrow.cpp
 * @brief jitkc:conv_narrow_{fwd,bwd,wrw} on the device, through each engine's own match, workspace
 *        query, prepare (JIT compiles of the main descriptor and its auxiliary, from the jitkc source
 *        tree) and launch (prepare + main, or main + reduce, in the carved workspace), against hipDNN's
 *        CPU reference convolution, in f32, f16 and bf16 and both layouts. Every catalog knob vector the
 *        engine admits for a case runs, and relaunches bit-identical.
 *
 * The cases are classes of the original's device test (TestGpuConvNarrow.cpp): output-layer heads
 * (3x3, 3x3x3 streaming and per tap, 1x7), stem input gradients (7x7 and 3x3 at stride 2, 3x3x3),
 * backward weights of both sides (3x3 output layer, 7x7 / 4x4 stems), and convolution mode. The
 * kernels' exhaustive check over every catalog vector and edge is the jitkc tree test
 * (test_conv_narrow.cpp, test_conv_narrow_wrw.cpp).
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_flatbuffers_sdk::data_objects::ConvMode;
using hipdnn_flatbuffers_sdk::data_objects::DataType;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv::ConvDirection;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

std::string engineName(ConvDirection direction)
{
    static const std::array<std::string, 3> s_names{
        "conv_narrow_fwd", "conv_narrow_bwd", "conv_narrow_wrw"};
    return s_names.at(static_cast<size_t>(direction));
}

std::string directionTag(ConvDirection direction)
{
    static const std::array<std::string, 3> s_tags{"FWD", "BWD", "WRW"};
    return s_tags.at(static_cast<size_t>(direction));
}

PackSymbols narrowPack(ConvDirection direction)
{
    // PackSymbols holds views: the strings live for the process.
    static const std::array<std::array<std::string, 5>, 3> s_symbols = [] {
        std::array<std::array<std::string, 5>, 3> symbols{};
        for(const auto d :
            {ConvDirection::FORWARD, ConvDirection::BACKWARD_DATA, ConvDirection::BACKWARD_WEIGHTS})
        {
            const auto name = engineName(d);
            symbols.at(static_cast<size_t>(d)) = {"jitkc:" + name,
                                                  "jitkc." + name + ".graph_match",
                                                  "jitkc." + name + ".kernel_match",
                                                  "jitkc." + name + ".score",
                                                  "jitkc." + name + ".dispatch"};
        }
        return symbols;
    }();
    const auto& sym = s_symbols.at(static_cast<size_t>(direction));
    return {sym[0],
            sym[1],
            "",
            sym[2],
            sym[3],
            sym[4],
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

/// The descriptor directory of the direction's engine in the jitkc source tree, or empty.
std::filesystem::path narrowDirectory(ConvDirection direction)
{
#ifdef HKP_JITKC_ENGINES_DIR
    const std::string dir
        = direction == ConvDirection::BACKWARD_WEIGHTS ? "conv_narrow_wrw" : "conv_narrow";
    auto directory
        = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "narrow" / "kernels" / dir;
    if(std::filesystem::is_regular_file(directory / (engineName(direction) + ".jitkcd.json")))
    {
        return directory;
    }
#endif
    (void)direction;
    return {};
}

/// The filter class knob of @p shape ("<fd>x<fr>x<fs>s<sw>"; backward weights without the stride).
std::string filterClass(const ConvShape& shape, ConvDirection direction)
{
    const auto lead = 3 - shape.filter.size();
    std::array<int64_t, 3> f{1, 1, 1};
    for(size_t a = 0; a < shape.filter.size(); ++a)
    {
        f.at(lead + a) = shape.filter[a];
    }
    std::string name
        = std::to_string(f[0]) + "x" + std::to_string(f[1]) + "x" + std::to_string(f[2]);
    if(direction != ConvDirection::BACKWARD_WEIGHTS)
    {
        name += "s" + std::to_string(shape.stride.back());
    }
    return name;
}

/// Every catalog knob vector the direction's descriptor could ship for @p shape's dtype and filter
/// class, as `jitkc` UKDs from the source tree naming the engine's auxiliary; the engine's kernel
/// matcher picks those it admits.
std::vector<KernelDefinition> candidates(const ConvShape& shape, ConvDirection direction)
{
    std::vector<KernelDefinition> out;
    const auto directory = narrowDirectory(direction);
    if(directory.empty())
    {
        return out;
    }
    const std::string dtype(jitkc_conv::jitkcDataTypeName(shape.dataType));
    const std::string filt = filterClass(shape, direction);
    const bool wrw = direction == ConvDirection::BACKWARD_WEIGHTS;
    const std::string aux
        = wrw ? R"({"conv_narrow_wrw_reduce":"conv_narrow_wrw_reduce.jitkcd.json"})"
              : R"({"conv_narrow_prepare":"conv_narrow_prepare.jitkcd.json"})";
    const std::vector<std::string> atoms{"valu",
                                         "mfma16_f16",
                                         "mfma16_bf16",
                                         "mfma16_f32",
                                         "mfma16x32_f16",
                                         "mfma16x32_bf16",
                                         "wmma11_f16",
                                         "wmma11_bf16",
                                         "wmma12_f16",
                                         "wmma12_bf16",
                                         "wmma125_f16",
                                         "wmma125_bf16",
                                         "wmma125_f32"};
    const auto base
        = [&](const std::string& atom, int64_t av, int64_t ko, const std::string& tile) {
              KernelDefinition kernel;
              kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
              kernel.source.sourceFile = engineName(direction) + ".jitkcd.json";
              kernel.metadata = {{"dtype", dtype},
                                 {"atom", atom},
                                 {"av", av},
                                 {"ko", ko},
                                 {"filt", filt},
                                 {"tile", tile},
                                 {jitkc_conv::AUXILIARIES_FIELD, aux}};
              kernel.originDirectory = directory;
              kernel.treeRoot = directory.parent_path();
              kernel.name = engineName(direction);
              for(const auto& part :
                  {atom, tile, "av" + std::to_string(av), "k" + std::to_string(ko)})
              {
                  kernel.name += '.';
                  kernel.name += part;
              }
              return kernel;
          };
    for(const auto& atom : atoms)
    {
        for(const int64_t av : {0, 1})
        {
            for(const int64_t ko : {1, 3, 4, 8})
            {
                if(wrw)
                {
                    for(const std::string tile : {"w32r2n8m1",
                                                  "w64r1n4m1",
                                                  "w32r2n4m1",
                                                  "w32r2n4m2",
                                                  "w32r2n8g2",
                                                  "w64r2n4g2",
                                                  "w32r2n4g4"})
                    {
                        for(const std::string side : {"k", "c"})
                        {
                            for(const int64_t xs : {1, 2, 4})
                            {
                                auto kernel = base(atom, av, ko, tile);
                                kernel.metadata["side"] = side;
                                kernel.metadata["xs"] = xs;
                                kernel.name += "." + side;
                                kernel.name += ".xs" + std::to_string(xs);
                                out.push_back(kernel);
                            }
                        }
                    }
                    continue;
                }
                for(const std::string tile : {"w64r1n4o2p3d0",
                                              "w32r2n4o2p1d1",
                                              "w64r2n8o1p2d0",
                                              "w32r4n4o2p0d0",
                                              "w64r2n4o2p0d0",
                                              "w32r2n4o2p0d0",
                                              "w32r2n4o2p0d1"})
                {
                    for(const int64_t cm : {0, 32, 64, 128, 320, 512})
                    {
                        auto kernel = base(atom, av, ko, tile);
                        kernel.metadata["bwd"] = direction == ConvDirection::BACKWARD_DATA;
                        kernel.metadata["cm"] = cm;
                        kernel.name += ".c" + std::to_string(cm);
                        out.push_back(kernel);
                    }
                }
            }
        }
    }
    return out;
}

void forEachIndex(const std::vector<int64_t>& dims,
                  const std::function<void(const std::vector<int64_t>&)>& visit)
{
    std::vector<int64_t> index(dims.size(), 0);
    while(true)
    {
        visit(index);
        size_t axis = dims.size();
        while(axis > 0)
        {
            --axis;
            if(++index[axis] < dims[axis])
            {
                break;
            }
            index[axis] = 0;
            if(axis == 0)
            {
                return;
            }
        }
    }
}

int64_t offsetOf(const std::vector<int64_t>& index, const std::vector<int64_t>& strides)
{
    int64_t offset = 0;
    for(size_t axis = 0; axis < index.size(); ++axis)
    {
        offset += index[axis] * strides[axis];
    }
    return offset;
}

template <typename T>
void reflectFilter(Tensor<T>& filter, Tensor<T>& reflected)
{
    const auto& dims = filter.dims();
    const auto* source = static_cast<const T*>(filter.rawHostData());
    auto* target = static_cast<T*>(reflected.rawHostData());
    forEachIndex(dims, [&](const std::vector<int64_t>& index) {
        auto mirror = index;
        for(size_t axis = 2; axis < dims.size(); ++axis)
        {
            mirror[axis] = dims[axis] - 1 - index[axis];
        }
        target[offsetOf(mirror, reflected.strides())] = source[offsetOf(index, filter.strides())];
    });
    reflected.markHostModified();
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

struct DeviceCase
{
    std::string name;
    ConvShape shape;
    ConvDirection direction = ConvDirection::FORWARD;
};

ConvShape conv(int64_t c,
               int64_t k,
               std::vector<int64_t> input,
               std::vector<int64_t> filter,
               std::vector<int64_t> stride,
               const std::vector<int64_t>& pad,
               bool channelsLast,
               int64_t n = 1)
{
    ConvShape shape;
    shape.n = n;
    shape.c = c;
    shape.k = k;
    shape.input = std::move(input);
    shape.filter = std::move(filter);
    shape.prePadding = pad;
    shape.postPadding = pad;
    shape.stride = std::move(stride);
    shape.dilation.assign(shape.input.size(), 1);
    shape.channelsLast = channelsLast;
    return shape;
}

std::vector<DeviceCase> deviceCases()
{
    std::vector<DeviceCase> cases;
    const auto bwd = ConvDirection::BACKWARD_DATA;
    const auto wrw = ConvDirection::BACKWARD_WEIGHTS;
    for(const bool cl : {true, false})
    {
        const std::string l = cl ? "Nhwc" : "Nchw";
        cases.push_back({l + "3x3K3", conv(32, 3, {21, 37}, {3, 3}, {1, 1}, {1, 1}, cl, 2)});
        cases.push_back({l + "3x3K4OddC", conv(19, 4, {13, 29}, {3, 3}, {1, 1}, {1, 1}, cl)});
        cases.push_back(
            {l + "3x3x3K3", conv(24, 3, {5, 9, 21}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, cl)});
        cases.push_back({l + "1x7K1", conv(32, 1, {150}, {7}, {1}, {3}, cl, 2)});
        auto mode = conv(32, 3, {15, 21}, {3, 3}, {1, 1}, {1, 1}, cl);
        mode.mode = ConvMode::CONVOLUTION;
        cases.push_back({l + "3x3K3ConvolutionMode", mode});

        cases.push_back({l + "Bwd3x3S2C3", conv(3, 24, {31, 39}, {3, 3}, {2, 2}, {1, 1}, cl), bwd});
        cases.push_back({l + "Bwd7x7S2C1", conv(1, 24, {20, 21}, {7, 7}, {2, 2}, {3, 3}, cl), bwd});
        cases.push_back(
            {l + "Bwd3x3x3C1", conv(1, 32, {7, 9, 11}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, cl), bwd});
        auto bmode = conv(3, 24, {19, 23}, {3, 3}, {2, 2}, {1, 1}, cl);
        bmode.mode = ConvMode::CONVOLUTION;
        cases.push_back({l + "Bwd3x3S2ConvolutionMode", bmode, bwd});

        cases.push_back(
            {l + "Wrw3x3K3", conv(32, 3, {21, 37}, {3, 3}, {1, 1}, {1, 1}, cl, 2), wrw});
        cases.push_back({l + "Wrw7x7S2C3", conv(3, 40, {23, 31}, {7, 7}, {2, 2}, {3, 3}, cl), wrw});
        cases.push_back({l + "Wrw4x4S4C3", conv(3, 48, {36, 44}, {4, 4}, {4, 4}, {0, 0}, cl), wrw});
        auto wmode = conv(24, 3, {4, 7, 9}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, cl);
        wmode.mode = ConvMode::CONVOLUTION;
        cases.push_back({l + "Wrw3x3x3K3ConvolutionMode", wmode, wrw});
    }
    return cases;
}

/// Runs one admitted UKD on the case: prepare, workspace, launch, relaunch, against @p expected.
template <typename T>
void runKernel(const DeviceCase& dc,
               const ConvGraphSpec& spec,
               const GraphFixture& fixture,
               const hipdnn_plugin_sdk::ingestor::BoundTokens& bound,
               const KernelDefinition& kernel,
               Tensor<T>& x,
               Tensor<T>& w,
               Tensor<T>& y,
               Tensor<T>& written,
               Tensor<T>& expected,
               float accumulationBound)
{
    const auto pack = narrowPack(dc.direction);
    const auto& handler = dispatchHandler(pack);
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), bound, kernel);
    ASSERT_GT(workspaceBytes, 0u) << kernel.name << ": every narrow plan carves a workspace";
    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
    try
    {
        prepared = handler.prepare(fixture.context(), bound, kernel);
    }
    catch(const hipdnn_plugin_sdk::HipdnnPluginException& e)
    {
        if(e.getStatus() == HIPDNN_PLUGIN_STATUS_NOT_APPLICABLE
           && std::getenv("JITKC_WORKER_PATH") == nullptr)
        {
            GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH): " << e.what();
        }
        FAIL() << kernel.name << ": prepare: " << e.what();
    }
    ASSERT_NE(prepared, nullptr);
    void* workspace = nullptr;
    ASSERT_EQ(hipMalloc(&workspace, workspaceBytes), hipSuccess);
    written.fillWithSentinelValue();
    const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{Y_UID, y.rawDeviceData()}};
    const Handle handle;
    const auto launch = [&] {
        handler.launch(
            handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace);
    };
    launch();
    ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
    EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
        launch, handle.getStream(), written, workspace, workspaceBytes))
        << kernel.name;
    written.markDeviceModified();
    (void)hipFree(workspace);
    (void)spec;

    const auto* actual = static_cast<const T*>(written.rawHostData());
    const auto* want = static_cast<const T*>(expected.rawHostData());
    int64_t mismatches = 0;
    forEachIndex(written.dims(), [&](const std::vector<int64_t>& index) {
        const auto got = static_cast<float>(actual[offsetOf(index, written.strides())]);
        const auto ref = static_cast<float>(want[offsetOf(index, expected.strides())]);
        const float tolerance
            = accumulationBound + 2.0f * storageEpsilon<T>() * (std::fabs(ref) + 1e-3f);
        if(!(std::fabs(got - ref) <= tolerance) && ++mismatches <= 3)
        {
            ADD_FAILURE() << kernel.name << " at linear index "
                          << offsetOf(index, written.strides()) << ": got " << got << ", want "
                          << ref << ", tolerance " << tolerance;
        }
    });
    EXPECT_EQ(mismatches, 0) << kernel.name;
}

template <typename T>
void runCase(const DeviceCase& dc)
{
    ConvShape shape = dc.shape;
    shape.dataType = dataTypeOf<T>();
    if(narrowDirectory(dc.direction).empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const auto spec = specFor(shape, dc.direction);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto pack = narrowPack(dc.direction);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the engine refused a case it should serve";

    Tensor<T> x(spec.x.dims, spec.x.strides);
    Tensor<T> w(spec.w.dims, spec.w.strides);
    Tensor<T> y(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 4321;
    Tensor<T>* written = &y;
    if(dc.direction == ConvDirection::FORWARD)
    {
        x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
        w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    }
    else if(dc.direction == ConvDirection::BACKWARD_DATA)
    {
        y.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
        w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
        written = &x;
    }
    else
    {
        x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
        y.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
        written = &w;
    }

    const bool reflect = shape.mode == ConvMode::CONVOLUTION;
    Tensor<T> reference(written->dims(), written->strides());
    Tensor<T> reflectedW(spec.w.dims, spec.w.strides);
    if(reflect && dc.direction != ConvDirection::BACKWARD_WEIGHTS)
    {
        reflectFilter(w, reflectedW);
    }
    const Tensor<T>& filterForReference = reflect ? reflectedW : w;
    if(dc.direction == ConvDirection::FORWARD)
    {
        CpuFpReferenceConvolution::fprop(x,
                                         filterForReference,
                                         reference,
                                         shape.stride,
                                         shape.dilation,
                                         shape.prePadding,
                                         shape.postPadding);
    }
    else if(dc.direction == ConvDirection::BACKWARD_DATA)
    {
        CpuFpReferenceConvolution::dgrad(reference,
                                         filterForReference,
                                         y,
                                         shape.stride,
                                         shape.dilation,
                                         shape.prePadding,
                                         shape.postPadding);
    }
    else
    {
        CpuFpReferenceConvolution::wgrad(
            x, reference, y, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
        if(reflect)
        {
            reflectFilter(reference, reflectedW);
        }
    }
    Tensor<T>& expected
        = reflect && dc.direction == ConvDirection::BACKWARD_WEIGHTS ? reflectedW : reference;

    const auto output = shape.output();
    int64_t filterElements = 1;
    int64_t outElements = 1;
    for(size_t axis = 0; axis < shape.filter.size(); ++axis)
    {
        filterElements *= shape.filter[axis];
        outElements *= output[axis];
    }
    int64_t reduction = shape.n * outElements;
    if(dc.direction == ConvDirection::FORWARD)
    {
        reduction = shape.c * filterElements;
    }
    else if(dc.direction == ConvDirection::BACKWARD_DATA)
    {
        reduction = shape.k * filterElements;
    }
    const float accumulationBound = 1e-6f * static_cast<float>(reduction);

    int admitted = 0;
    for(const auto& kernel : candidates(shape, dc.direction))
    {
        if(!matchesKernel(pack, fixture.context(), kernel, *bound))
        {
            continue;
        }
        ++admitted;
        runKernel<T>(
            dc, spec, fixture, *bound, kernel, x, w, y, *written, expected, accumulationBound);
        if(::testing::Test::HasFatalFailure() || ::testing::Test::IsSkipped())
        {
            return;
        }
    }
    EXPECT_GT(admitted, 0) << "no catalog vector admitted the case";
}

class TestGpuJitkcConvNarrow : public ::testing::TestWithParam<DeviceCase>
{
};

TEST_P(TestGpuJitkcConvNarrow, Float)
{
    SKIP_IF_NO_DEVICES();
    runCase<float>(GetParam());
}

TEST_P(TestGpuJitkcConvNarrow, Half)
{
    SKIP_IF_NO_DEVICES();
    runCase<Half>(GetParam());
}

TEST_P(TestGpuJitkcConvNarrow, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCase<BFloat16>(GetParam());
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvNarrow,
                         ::testing::ValuesIn(deviceCases()),
                         [](const auto& info) {
                             return info.param.name + "_" + directionTag(info.param.direction);
                         });

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
