// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/types.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/ArchMatch.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>
#include <hipdnn_test_sdk/utilities/CpuFpReferenceConvolution.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/ConvDeterminismTestSupport.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvGroupValu.cpp
 * @brief jitkc:conv_group_valu_{fwd,bwd} on the device, through each engine's own match,
 *        workspace query, prepare (JIT compiles of the descriptor's prepare and main stages) and
 *        launch, against hipDNN's CPU reference convolution in f32, f16 and bf16. Every catalog
 *        UKD the device's arch takes that serves a case runs it; each is relaunched over a
 *        scrambled workspace and must reproduce its bits. The cases are the hip kernel provider's
 *        CONV_GROUP_VALU device cases, the inf-at-row-end parity cases among them.
 *
 * The JIT compile runs in jitkc-worker. When the worker is not where the client looks, the cases
 * skip unless JITKC_WORKER_PATH is set; with it set, a failed compile fails the case.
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

bool isForward(ConvDirection direction)
{
    return direction == ConvDirection::FORWARD;
}

std::string directionStem(ConvDirection direction)
{
    return isForward(direction) ? "conv_group_valu_fwd" : "conv_group_valu_bwd";
}

PackSymbols groupValuPack(ConvDirection direction)
{
    if(isForward(direction))
    {
        return {"jitkc:conv_group_valu_fwd",
                "jitkc.conv_group_valu_fwd.graph_match",
                "",
                "jitkc.conv_group_valu_fwd.kernel_match",
                "jitkc.conv_group_valu_fwd.score",
                "jitkc.conv_group_valu_fwd.dispatch",
                "jitkc_conv.x.uid",
                "jitkc_conv.w.uid",
                "jitkc_conv.y.uid"};
    }
    return {"jitkc:conv_group_valu_bwd",
            "jitkc.conv_group_valu_bwd.graph_match",
            "",
            "jitkc.conv_group_valu_bwd.kernel_match",
            "jitkc.conv_group_valu_bwd.score",
            "jitkc.conv_group_valu_bwd.dispatch",
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

/// Filter class (fd, sw) and tile (kb, cb, p, nw) of one catalog UKD (fr = fs = 3, dw = pw = 1).
struct CatalogTile
{
    int64_t fd, sw, kb, cb, p, nw;
};

/// The descriptors' `hipdnn.catalog` (the hip kernel provider's shipped valu and mma tiles).
std::vector<CatalogTile> catalogTiles(ConvDirection direction)
{
    const std::vector<std::array<int64_t, 4>> f3{{8, 1, 8, 4},
                                                 {4, 1, 8, 2},
                                                 {4, 1, 2, 2},
                                                 {2, 4, 2, 2},
                                                 {4, 1, 8, 4},
                                                 {16, 1, 4, 2},
                                                 {8, 1, 4, 4},
                                                 {16, 1, 2, 4},
                                                 {4, 4, 4, 2},
                                                 {2, 1, 8, 2},
                                                 {1, 1, 4, 2},
                                                 {4, 2, 8, 2},
                                                 {8, 2, 4, 2}};
    const std::vector<std::array<int64_t, 4>> f333{{8, 1, 2, 4},
                                                   {4, 1, 4, 4},
                                                   {4, 1, 2, 2},
                                                   {2, 1, 2, 4},
                                                   {8, 1, 4, 2},
                                                   {4, 2, 2, 2},
                                                   {8, 1, 2, 2},
                                                   {1, 1, 4, 2},
                                                   {4, 2, 4, 2}};
    const std::vector<std::array<int64_t, 4>> f3s2
        = isForward(direction) ? std::vector<std::array<int64_t, 4>>{{8, 1, 8, 4},
                                                                     {16, 1, 2, 4},
                                                                     {4, 1, 4, 4},
                                                                     {4, 1, 2, 4},
                                                                     {2, 1, 2, 4},
                                                                     {1, 1, 4, 2},
                                                                     {4, 2, 4, 2}}
                               : std::vector<std::array<int64_t, 4>>{{4, 4, 8, 4},
                                                                     {8, 2, 2, 4},
                                                                     {16, 1, 2, 4},
                                                                     {8, 4, 2, 4},
                                                                     {1, 1, 4, 2},
                                                                     {4, 2, 4, 2}};
    const std::vector<std::array<int64_t, 4>> f333s2
        = isForward(direction)
              ? std::vector<std::array<int64_t, 4>>{{4, 1, 2, 2},
                                                    {8, 1, 2, 4},
                                                    {4, 1, 2, 4},
                                                    {2, 1, 2, 2},
                                                    {1, 1, 4, 2},
                                                    {4, 2, 4, 2}}
              : std::vector<std::array<int64_t, 4>>{
                    {8, 4, 4, 4}, {4, 4, 4, 4}, {4, 4, 2, 4}, {1, 1, 4, 2}, {4, 2, 4, 2}};
    std::vector<CatalogTile> tiles;
    const auto add
        = [&tiles](int64_t fd, int64_t sw, const std::vector<std::array<int64_t, 4>>& list) {
              for(const auto& t : list)
              {
                  tiles.push_back({fd, sw, t[0], t[1], t[2], t[3]});
              }
          };
    add(1, 1, f3);
    add(1, 2, f3s2);
    add(3, 1, f333);
    add(3, 2, f333s2);
    return tiles;
}

/// The catalog UKDs of @p direction in @p dtype and @p layout, from the descriptor in the jitkc
/// source tree; empty without the tree beside this binary.
std::vector<KernelDefinition>
    catalogKernels(ConvDirection direction, const std::string& dtype, const std::string& layout)
{
    std::vector<KernelDefinition> kernels;
#ifdef HKP_JITKC_ENGINES_DIR
    const std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                            / "group_valu" / "kernels" / "conv_group_valu";
    if(!std::filesystem::is_regular_file(directory / (directionStem(direction) + ".jitkcd.json")))
    {
        return kernels;
    }
    for(const auto& t : catalogTiles(direction))
    {
        KernelDefinition kernel;
        kernel.name = directionStem(direction);
        kernel.name.append(".").append(dtype).append(".").append(layout);
        kernel.name.append(".f")
            .append(std::to_string(t.fd))
            .append("s")
            .append(std::to_string(t.sw));
        kernel.name.append(".k")
            .append(std::to_string(t.kb))
            .append("c")
            .append(std::to_string(t.cb));
        kernel.name.append("p")
            .append(std::to_string(t.p))
            .append("w")
            .append(std::to_string(t.nw));
        kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
        kernel.source.sourceFile = directionStem(direction) + ".jitkcd.json";
        kernel.metadata = {{"direction", std::string(isForward(direction) ? "fwd" : "bwd")},
                           {"dtype", dtype},
                           {"layout", layout},
                           {"fd", t.fd},
                           {"fr", int64_t{3}},
                           {"fs", int64_t{3}},
                           {"sw", t.sw},
                           {"dw", int64_t{1}},
                           {"pw", int64_t{1}},
                           {"kb", t.kb},
                           {"cb", t.cb},
                           {"p", t.p},
                           {"nw", t.nw}};
        kernel.originDirectory = directory;
        kernel.treeRoot = directory.parent_path();
        kernels.push_back(std::move(kernel));
    }
#else
    (void)direction;
    (void)dtype;
    (void)layout;
#endif
    return kernels;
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

/// |t|, element by element, into @p out (the magnitude bound of the reference's sum).
template <typename T>
void absolute(Tensor<T>& t, Tensor<T>& out)
{
    const auto* source = static_cast<const T*>(t.rawHostData());
    auto* target = static_cast<T*>(out.rawHostData());
    forEachIndex(t.dims(), [&](const std::vector<int64_t>& index) {
        target[offsetOf(index, out.strides())]
            = static_cast<T>(std::fabs(static_cast<float>(source[offsetOf(index, t.strides())])));
    });
    out.markHostModified();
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

ConvShape conv(int64_t n,
               int64_t c,
               int64_t k,
               int64_t groups,
               std::vector<int64_t> input,
               std::vector<int64_t> filter,
               const std::vector<int64_t>& pad,
               std::vector<int64_t> stride,
               bool channelsLast)
{
    ConvShape shape;
    shape.n = n;
    shape.c = c;
    shape.k = k;
    shape.groups = groups;
    shape.input = std::move(input);
    shape.filter = std::move(filter);
    shape.prePadding = pad;
    shape.postPadding = pad;
    shape.stride = std::move(stride);
    shape.dilation.assign(shape.input.size(), 1);
    shape.channelsLast = channelsLast;
    return shape;
}

struct DeviceCase
{
    std::string name;
    ConvShape shape;
    ConvDirection direction = ConvDirection::FORWARD;
    bool infAtRowEnd = false;
};

std::vector<DeviceCase> deviceCases()
{
    std::vector<DeviceCase> cases;
    const auto both = [&cases](const std::string& name, const ConvShape& shape, bool inf = false) {
        cases.push_back({"Fwd" + name, shape, ConvDirection::FORWARD, inf});
        cases.push_back({"Bwd" + name, shape, ConvDirection::BACKWARD_DATA, inf});
    };
    both("Grouped4Nchw", conv(3, 16, 16, 4, {14, 14}, {3, 3}, {1, 1}, {1, 1}, false));
    both("Grouped8Nhwc", conv(3, 32, 16, 4, {9, 13}, {3, 3}, {1, 1}, {1, 1}, true));
    both("RaggedNchw", conv(2, 8, 8, 2, {13, 11}, {3, 3}, {1, 1}, {1, 1}, false));
    both("Stride2Nchw", conv(2, 16, 16, 4, {15, 17}, {3, 3}, {1, 1}, {2, 2}, false));
    both("Stride2Nhwc", conv(2, 16, 16, 4, {15, 16}, {3, 3}, {1, 1}, {2, 2}, true));
    both("ThreeD", conv(2, 8, 8, 2, {5, 6, 7}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, false));
    both("ThreeDNhwc", conv(2, 8, 8, 2, {5, 6, 7}, {3, 3, 3}, {1, 1, 1}, {1, 1, 1}, true));
    both("ThreeDStride2", conv(2, 8, 16, 2, {7, 8, 9}, {3, 3, 3}, {1, 1, 1}, {2, 2, 2}, false));
    auto convolution = conv(2, 16, 16, 4, {10, 12}, {3, 3}, {1, 1}, {1, 1}, false);
    convolution.mode = ConvMode::CONVOLUTION;
    both("ConvolutionMode", convolution);
    auto height = conv(2, 8, 8, 2, {17, 16}, {3, 3}, {2, 1}, {2, 1}, false);
    height.dilation = {2, 1};
    both("HeightStrideDilation", height);
    auto bwdDil = conv(2, 8, 8, 2, {11, 12}, {3, 3}, {2, 1}, {1, 1}, false);
    bwdDil.dilation = {2, 1};
    cases.push_back({"BwdHeightDilation", bwdDil, ConvDirection::BACKWARD_DATA, false});
    both("InfAtRowEndNchw", conv(2, 8, 8, 2, {7, 13}, {3, 3}, {1, 1}, {1, 1}, false), true);
    both("InfAtRowEndNhwc", conv(2, 8, 8, 2, {7, 13}, {3, 3}, {1, 1}, {1, 1}, true), true);
    return cases;
}

template <typename T>
void runCase(ConvShape shape, ConvDirection direction, bool infAtRowEnd)
{
    shape.dataType = dataTypeOf<T>();
    const bool bwd = !isForward(direction);
    const auto spec = specFor(shape, direction);
    const GraphFixture fixture(buildGraph(spec), currentDeviceProperties());
    const auto pack = groupValuPack(direction);
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value()) << "the engine refused a case it should serve";
    const auto kernels = catalogKernels(direction,
                                        std::string(jitkc_conv::jitkcDataTypeName(shape.dataType)),
                                        shape.channelsLast ? "nhwc" : "nchw");
    if(kernels.empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }

    Tensor<T> x(spec.x.dims, spec.x.strides);
    Tensor<T> w(spec.w.dims, spec.w.strides);
    Tensor<T> y(spec.y.dims, spec.y.strides);
    constexpr unsigned int SEED = 4242;
    Tensor<T>& in = bwd ? y : x;
    Tensor<T>& out = bwd ? x : y;
    in.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    if(infAtRowEnd)
    {
        const auto& d = in.dims();
        std::vector<int64_t> at(d.size(), 0);
        at[0] = d[0] - 1;
        at[1] = d[1] - 1;
        at[d.size() - 2] = d[d.size() - 2] / 2;
        at[d.size() - 1] = d[d.size() - 1] - 1;
        static_cast<T*>(in.rawHostData())[offsetOf(at, in.strides())]
            = static_cast<T>(std::numeric_limits<float>::infinity());
        in.markHostModified();
    }
    const bool reflect = shape.mode == ConvMode::CONVOLUTION;
    Tensor<T> reflectedW(w.dims(), w.strides());
    if(reflect)
    {
        reflectFilter(w, reflectedW);
    }
    Tensor<T>& filter = reflect ? reflectedW : w;
    Tensor<T> aIn(in.dims(), in.strides());
    Tensor<T> aW(w.dims(), w.strides());
    absolute(in, aIn);
    absolute(filter, aW);
    Tensor<T> reference(out.dims(), out.strides());
    Tensor<T> magnitude(out.dims(), out.strides());
    if(bwd)
    {
        CpuFpReferenceConvolution::dgrad<T, T, T, double>(reference,
                                                          filter,
                                                          y,
                                                          shape.stride,
                                                          shape.dilation,
                                                          shape.prePadding,
                                                          shape.postPadding);
        CpuFpReferenceConvolution::dgrad<T, T, T, double>(
            magnitude, aW, aIn, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    }
    else
    {
        CpuFpReferenceConvolution::fprop<T, T, T, double>(x,
                                                          filter,
                                                          reference,
                                                          shape.stride,
                                                          shape.dilation,
                                                          shape.prePadding,
                                                          shape.postPadding);
        CpuFpReferenceConvolution::fprop<T, T, T, double>(
            aIn, aW, magnitude, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    }
    const auto* expected = static_cast<const T*>(reference.rawHostData());
    const auto* bounds = static_cast<const T*>(magnitude.rawHostData());

    const auto& handler = dispatchHandler(pack);
    int ran = 0;
    for(const auto& kernel : kernels)
    {
        if(!matchesKernel(pack, fixture.context(), kernel, *bound))
        {
            continue;
        }
        SCOPED_TRACE(kernel.name);
        ++ran;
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
        const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
        ASSERT_GT(workspaceBytes, 0u);
        void* workspace = nullptr;
        ASSERT_EQ(hipMalloc(&workspace, workspaceBytes), hipSuccess);
        out.fillWithSentinelValue();
        const std::array<hipdnnPluginDeviceBuffer_t, 3> buffers{
            hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
            hipdnnPluginDeviceBuffer_t{Y_UID, y.rawDeviceData()}};
        const Handle handle;
        const auto launch = [&] {
            handler.launch(handle,
                           *prepared,
                           buffers.data(),
                           static_cast<uint32_t>(buffers.size()),
                           workspace);
        };
        launch();
        ASSERT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
        // Deterministic: a second launch over a scrambled workspace gives the same bits.
        EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
            launch, handle.getStream(), out, workspace, workspaceBytes));
        ASSERT_EQ(hipFree(workspace), hipSuccess);
        out.markDeviceModified();
        const auto* actual = static_cast<const T*>(out.rawHostData());
        int64_t mismatches = 0;
        int64_t nonFinite = 0;
        forEachIndex(out.dims(), [&](const std::vector<int64_t>& index) {
            const auto got = static_cast<float>(actual[offsetOf(index, out.strides())]);
            const auto want = static_cast<float>(expected[offsetOf(index, reference.strides())]);
            const auto mag = static_cast<float>(bounds[offsetOf(index, magnitude.strides())]);
            if(!std::isfinite(want))
            {
                // An output the inf reaches: it must not come back finite.
                ++nonFinite;
                if(std::isfinite(got) && ++mismatches <= 5)
                {
                    ADD_FAILURE() << "at linear index " << offsetOf(index, out.strides())
                                  << ": got " << got << ", want " << want;
                }
                return;
            }
            const float tolerance
                = 8.0f * 1.2e-7f * mag + 2.0f * storageEpsilon<T>() * std::fabs(want) + 1e-6f;
            if(!(std::fabs(got - want) <= tolerance) && ++mismatches <= 5)
            {
                ADD_FAILURE() << "at linear index " << offsetOf(index, out.strides()) << ": got "
                              << got << ", want " << want << ", tolerance " << tolerance;
            }
        });
        EXPECT_EQ(mismatches, 0);
        if(infAtRowEnd)
        {
            EXPECT_GT(nonFinite, 0) << "the inf reached no output: the case does not test it";
        }
    }
    EXPECT_GE(ran, 1) << "no catalog config serves this case on "
                      << fixture.deviceProperties().gcnArchName;
}

class TestGpuJitkcConvGroupValu : public ::testing::TestWithParam<DeviceCase>
{
};

TEST_P(TestGpuJitkcConvGroupValu, Float)
{
    SKIP_IF_NO_DEVICES();
    runCase<float>(GetParam().shape, GetParam().direction, GetParam().infAtRowEnd);
}

TEST_P(TestGpuJitkcConvGroupValu, Half)
{
    SKIP_IF_NO_DEVICES();
    runCase<Half>(GetParam().shape, GetParam().direction, GetParam().infAtRowEnd);
}

TEST_P(TestGpuJitkcConvGroupValu, BFloat16)
{
    SKIP_IF_NO_DEVICES();
    runCase<BFloat16>(GetParam().shape, GetParam().direction, GetParam().infAtRowEnd);
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuJitkcConvGroupValu,
                         ::testing::ValuesIn(deviceCases()),
                         [](const auto& info) { return info.param.name; });

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
