// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <type_traits>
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
#include "engines/jitkc/conv/common/JitkcConvEpilogueTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvGroupValuFused.cpp
 * @brief jitkc:conv_group_valu_fwd with a fused pointwise epilogue on the device, through the
 *        engine's own match, workspace query, prepare (JIT of the prepare and main stages, the main
 *        one with the fusion request) and launch: bias, scale, residual (per-element, in the other
 *        layout), device and constant scalars, clipped relu and smooth activations, in every
 *        element type, channels-first and channels-last, 2-D (unit stride and stride 2) and 3-D.
 *        Per case the first and the last catalog UKD the device admits run (different tiles, so
 *        both full and ragged column groups), against the CPU convolution in f32 and an f64
 *        chain. A relaunch over a scrambled workspace is bit-identical.
 *
 * Without JITKC_WORKER_PATH the cases skip when the compile is unavailable; with it set, a failed
 * compile fails the case.
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_epilogue_test;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;
using hipdnn_test_sdk::utilities::CpuFpReferenceConvolution;
using jitkc_conv_test::ConvShape;
using jitkc_conv_test::W_UID;
using jitkc_conv_test::X_UID;

using Half = hipdnn_data_sdk::types::half;
using BFloat16 = hipdnn_data_sdk::types::bfloat16;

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

/// The unit roundoff of the stored element type.
template <typename T>
double storageEpsilon()
{
    if constexpr(std::is_same_v<T, float>)
    {
        return 1.2e-7;
    }
    else if constexpr(std::is_same_v<T, Half>)
    {
        return 9.8e-4;
    }
    else
    {
        return 7.9e-3;
    }
}

/// Calls @p visit with every multi-index of @p dims, last axis fastest.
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

struct FusedCase
{
    std::string name;
    std::vector<Step> steps;
};

/// Bias + relu; scale, a residual in the other layout and a clipped leaky relu; a device scalar,
/// a reversed constant and smooth activations.
std::vector<FusedCase> chains()
{
    std::vector<FusedCase> cases;
    cases.push_back({"BiasRelu", {bias(), relu()}});
    auto zOther = residual();
    zOther.otherLayout = true;
    cases.push_back({"ScaleResidualClippedRelu", {scale(), zOther, relu(-1.0F, 6.0F, 0.1F)}});
    auto sub = binary(PointwiseMode::SUB, OperandKind::CONSTANT);
    sub.value = 0.25F;
    sub.operandFirst = true;
    Step swish = unary(PointwiseMode::SWISH_FWD);
    swish.swishBeta = 1.5F;
    cases.push_back({"ScalarsAndActivations",
                     {binary(PointwiseMode::ADD, OperandKind::DEVICE_SCALAR),
                      sub,
                      swish,
                      unary(PointwiseMode::GELU_APPROX_TANH_FWD),
                      unary(PointwiseMode::SIGMOID_FWD)}});
    return cases;
}

PackSymbols groupValuFwdPack()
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

/// Filter class (fd, sw) and tile (kb, cb, p, nw) of one forward catalog UKD (fr = fs = 3,
/// dw = pw = 1): the descriptor's `hipdnn.catalog` (TestGpuJitkcConvGroupValu.cpp's list).
struct CatalogTile
{
    int64_t fd, sw, kb, cb, p, nw;
};

std::vector<CatalogTile> catalogTiles()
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
    const std::vector<std::array<int64_t, 4>> f3s2{{8, 1, 8, 4},
                                                   {16, 1, 2, 4},
                                                   {4, 1, 4, 4},
                                                   {4, 1, 2, 4},
                                                   {2, 1, 2, 4},
                                                   {1, 1, 4, 2},
                                                   {4, 2, 4, 2}};
    const std::vector<std::array<int64_t, 4>> f333s2{
        {4, 1, 2, 2}, {8, 1, 2, 4}, {4, 1, 2, 4}, {2, 1, 2, 2}, {1, 1, 4, 2}, {4, 2, 4, 2}};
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

/// The forward catalog UKDs in @p dtype and @p layout from the jitkc source tree; empty without it.
std::vector<KernelDefinition> catalogKernels(const std::string& dtype, const std::string& layout)
{
    std::vector<KernelDefinition> kernels;
    const auto tiles = catalogTiles();
#ifdef HKP_JITKC_ENGINES_DIR
    const std::filesystem::path directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv")
                                            / "group_valu" / "kernels" / "conv_group_valu";
    if(!std::filesystem::is_regular_file(directory / "conv_group_valu_fwd.jitkcd.json"))
    {
        return kernels;
    }
    for(const auto& t : tiles)
    {
        KernelDefinition kernel;
        kernel.name = "conv_group_valu_fwd." + dtype + "." + layout + ".f" + std::to_string(t.fd)
                      + "s" + std::to_string(t.sw) + ".k" + std::to_string(t.kb) + "c"
                      + std::to_string(t.cb) + "p" + std::to_string(t.p) + "w"
                      + std::to_string(t.nw);
        kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
        kernel.source.sourceFile = "conv_group_valu_fwd.jitkcd.json";
        kernel.metadata = {{"direction", std::string("fwd")},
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
    (void)tiles;
    (void)dtype;
    (void)layout;
#endif
    return kernels;
}

ConvShape conv(int64_t n,
               int64_t c,
               int64_t k,
               int64_t groups,
               std::vector<int64_t> input,
               std::vector<int64_t> filter,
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
    shape.prePadding.assign(shape.input.size(), 1);
    shape.postPadding.assign(shape.input.size(), 1);
    shape.stride = std::move(stride);
    shape.dilation.assign(shape.input.size(), 1);
    shape.channelsLast = channelsLast;
    return shape;
}

/// Grouped 3x3 and 3x3x3 cases of TestGpuJitkcConvGroupValu.cpp, in both layouts.
std::vector<ConvShape> shapes()
{
    return {conv(3, 16, 16, 4, {14, 14}, {3, 3}, {1, 1}, false),
            conv(3, 32, 16, 4, {9, 13}, {3, 3}, {1, 1}, true),
            conv(2, 16, 16, 4, {15, 17}, {3, 3}, {2, 2}, false),
            conv(2, 8, 8, 2, {5, 6, 7}, {3, 3, 3}, {1, 1, 1}, true)};
}

/// The outcome of one fused run.
enum class Outcome
{
    RAN,
    DECLINED, ///< the engine's kernel matcher declined the UKD for the fused graph
    NO_JIT, ///< the compile is unavailable here (skip)
};

/// Runs @p fused on @p shapeIn with @p kernel through @p pack, against the f32 CPU convolution and
/// an f64 chain: @p accumulation bounds the convolution's f32 accumulation error.
template <typename T>
Outcome runFused(const PackSymbols& pack,
                 const ConvShape& shapeIn,
                 const FusedCase& fused,
                 const KernelDefinition& kernel,
                 double accumulation)
{
    auto shape = shapeIn;
    shape.dataType = dataTypeOf<T>();
    auto steps = fused.steps;
    for(auto& step : steps)
    {
        step.operandType = shape.dataType;
    }
    auto spec = fusedSpecFor(shape, steps);
    const GraphFixture fixture(buildFusedGraph(spec), currentDeviceProperties());
    const auto bound = matchesGraph(pack, fixture.context());
    EXPECT_TRUE(bound.has_value()) << "the engine refused a fused graph it should serve";
    if(!bound.has_value())
    {
        return Outcome::RAN;
    }
    if(!matchesKernel(pack, fixture.context(), kernel, *bound))
    {
        return Outcome::DECLINED;
    }
    const auto& handler = dispatchHandler(pack);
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
            return Outcome::NO_JIT;
        }
        ADD_FAILURE() << kernel.name << ": prepare: " << e.what();
        return Outcome::RAN;
    }
    const size_t workspaceBytes = handler.workspaceBytes(fixture.context(), *bound, kernel);
    void* workspace = nullptr;
    if(workspaceBytes > 0 && hipMalloc(&workspace, workspaceBytes) != hipSuccess)
    {
        ADD_FAILURE() << kernel.name << ": workspace allocation";
        return Outcome::RAN;
    }

    const TensorSpec& outSpec = spec.tensors.back().tensor;
    Tensor<T> x(spec.conv.x.dims, spec.conv.x.strides);
    Tensor<T> w(spec.conv.w.dims, spec.conv.w.strides);
    Tensor<T> y(outSpec.dims, outSpec.strides);
    constexpr unsigned int SEED = 4321;
    x.fillTensorWithRandomValues(-1.0f, 1.0f, SEED);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, SEED + 1);
    y.fillWithSentinelValue();

    std::vector<std::unique_ptr<Tensor<T>>> operands(steps.size());
    std::vector<hipdnnPluginDeviceBuffer_t> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{spec.tensors.back().uid, y.rawDeviceData()}};
    for(size_t i = 0; i < steps.size(); ++i)
    {
        const auto kind = steps[i].operand;
        if(kind == OperandKind::PER_CHANNEL || kind == OperandKind::PER_ELEMENT
           || kind == OperandKind::DEVICE_SCALAR)
        {
            const auto& entry = entryOf(spec, operandUid(i));
            operands[i] = std::make_unique<Tensor<T>>(entry.tensor.dims, entry.tensor.strides);
            operands[i]->fillTensorWithRandomValues(
                -1.0f, 1.0f, SEED + 10 + static_cast<unsigned>(i));
            buffers.push_back({operandUid(i), operands[i]->rawDeviceData()});
        }
    }

    const Handle handle;
    const auto launch = [&] {
        handler.launch(
            handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), workspace);
    };
    launch();
    EXPECT_EQ(hipStreamSynchronize(handle.getStream()), hipSuccess);
    EXPECT_TRUE(conv_determinism_test::relaunchReproducesOutput(
        launch, handle.getStream(), y, workspace, workspaceBytes))
        << kernel.name;
    y.markDeviceModified();
    if(workspace != nullptr)
    {
        (void)hipFree(workspace);
    }

    Tensor<float> conv(outSpec.dims, outSpec.strides);
    CpuFpReferenceConvolution::fprop(
        x, w, conv, shape.stride, shape.dilation, shape.prePadding, shape.postPadding);
    const auto* convHost = static_cast<const float*>(conv.rawHostData());
    const auto* actual = static_cast<const T*>(y.rawHostData());
    int64_t mismatches = 0;
    forEachIndex(outSpec.dims, [&](const std::vector<int64_t>& index) {
        auto v = static_cast<double>(convHost[offsetOf(index, outSpec.strides)]);
        for(size_t i = 0; i < steps.size(); ++i)
        {
            auto input = static_cast<double>(steps[i].value);
            if(operands[i] != nullptr)
            {
                const auto& entry = entryOf(spec, operandUid(i));
                std::vector<int64_t> at(index.size(), 0);
                for(size_t a = 0; a < index.size(); ++a)
                {
                    at[a] = entry.tensor.dims[a] == 1 ? 0 : index[a];
                }
                const auto* data = static_cast<const T*>(operands[i]->rawHostData());
                input = static_cast<double>(
                    static_cast<float>(data[offsetOf(at, entry.tensor.strides)]));
            }
            v = applyStep(steps[i], v, input);
        }
        const auto got
            = static_cast<double>(static_cast<float>(actual[offsetOf(index, outSpec.strides)]));
        // The convolution's bound passes through the chain (slope at most about 1.1 for these
        // steps), then the chain's own f32 work and the one rounding at the store.
        const double tolerance
            = 1.1 * accumulation + 3.0 * storageEpsilon<T>() * (1.0 + std::fabs(v));
        if(!(std::fabs(got - v) <= tolerance) && ++mismatches <= 3)
        {
            ADD_FAILURE() << kernel.name << " at offset " << offsetOf(index, outSpec.strides)
                          << ": " << got << " vs " << v << ", tolerance " << tolerance;
        }
    });
    EXPECT_EQ(mismatches, 0) << kernel.name;
    return Outcome::RAN;
}

template <typename T>
void runAll()
{
    SKIP_IF_NO_DEVICES();
    const auto pack = groupValuFwdPack();
    const std::string dtype(jitkc_conv::jitkcDataTypeName(dataTypeOf<T>()));
    if(catalogKernels(dtype, "nchw").empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    for(const auto& shape : shapes())
    {
        int64_t taps = 1;
        for(const int64_t f : shape.filter)
        {
            taps *= f;
        }
        // f32 accumulation over C / G x taps.
        const double accumulation = 1e-6 * static_cast<double>(shape.c / shape.groups * taps);
        const auto kernels = catalogKernels(dtype, shape.channelsLast ? "nhwc" : "nchw");
        for(const auto& fused : chains())
        {
            SCOPED_TRACE(fused.name + (shape.channelsLast ? " NHWC " : " NCHW ")
                         + std::to_string(shape.input.size()) + "-D stride "
                         + std::to_string(shape.stride.back()));
            // The first and the last UKD the case admits.
            int ran = 0;
            size_t first = kernels.size();
            for(size_t i = 0; i < kernels.size(); ++i)
            {
                const auto outcome = runFused<T>(pack, shape, fused, kernels[i], accumulation);
                if(outcome == Outcome::NO_JIT)
                {
                    GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH)";
                }
                if(outcome == Outcome::RAN)
                {
                    ++ran;
                    first = i;
                    break;
                }
            }
            for(size_t i = kernels.size(); i > first + 1; --i)
            {
                if(runFused<T>(pack, shape, fused, kernels[i - 1], accumulation) == Outcome::RAN)
                {
                    ++ran;
                    break;
                }
            }
            EXPECT_GE(ran, 1) << "no catalog UKD serves the case on "
                              << currentDeviceProperties().gcnArchName;
            if(::testing::Test::HasFatalFailure())
            {
                return;
            }
        }
    }
}

TEST(TestGpuJitkcConvGroupValuFused, Float)
{
    runAll<float>();
}

TEST(TestGpuJitkcConvGroupValuFused, Half)
{
    runAll<Half>();
}

TEST(TestGpuJitkcConvGroupValuFused, BFloat16)
{
    runAll<BFloat16>();
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
