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
#include "engines/jitkc/conv/common/JitkcConvPlan.hpp"
#include "engines/jitkc/conv/common/JitkcConvProblem.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvNarrowFused.cpp
 * @brief jitkc:conv_narrow_fwd with a fused pointwise epilogue on the device, through the
 *        engine's own match, workspace query, prepare (JIT of the main kernel with the fusion
 *        request, and its prepare auxiliary) and launch: bias, scale, residual (per-element, in the
 *        other layout), device and constant scalars, clipped relu and smooth activations, in every
 *        element type and both layouts, on output-layer heads (3x3 at K 3 and 4, 3x3x3, 1x7 at
 *        K 1). Per case the first vector-ALU UKD and the first matrix-core UKD the device admits
 *        run, against the CPU convolution in f32 and an f64 chain. A relaunch over a scrambled
 *        workspace is bit-identical; the vector-ALU form runs on every device, a matrix-core form
 *        on every CDNA device with matrix cores (gfx90a, gfx942, gfx950).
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

PackSymbols narrowFwdPack()
{
    return {"jitkc:conv_narrow_fwd",
            "jitkc.conv_narrow_fwd.graph_match",
            "",
            "jitkc.conv_narrow_fwd.kernel_match",
            "jitkc.conv_narrow_fwd.score",
            "jitkc.conv_narrow_fwd.dispatch",
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

/// The descriptor directory of conv_narrow_fwd in the jitkc source tree, or empty.
std::filesystem::path narrowDirectory()
{
#ifdef HKP_JITKC_ENGINES_DIR
    auto directory = (std::filesystem::path(HKP_JITKC_ENGINES_DIR) / "conv") / "narrow" / "kernels"
                     / "conv_narrow";
    if(std::filesystem::is_regular_file(directory / "conv_narrow_fwd.jitkcd.json"))
    {
        return directory;
    }
#endif
    return {};
}

/// The filter class knob of @p shape ("<fd>x<fr>x<fs>s<sw>").
std::string filterClass(const ConvShape& shape)
{
    const auto lead = 3 - shape.filter.size();
    std::array<int64_t, 3> f{1, 1, 1};
    for(size_t a = 0; a < shape.filter.size(); ++a)
    {
        f.at(lead + a) = shape.filter[a];
    }
    return std::to_string(f[0]) + "x" + std::to_string(f[1]) + "x" + std::to_string(f[2]) + "s"
           + std::to_string(shape.stride.back());
}

/// Every catalog knob vector conv_narrow_fwd could ship for @p shape's dtype and filter class
/// (TestGpuJitkcConvNarrow.cpp's candidates); the engine's kernel matcher picks those it admits.
std::vector<KernelDefinition> candidates(const ConvShape& shape)
{
    std::vector<KernelDefinition> out;
    const auto directory = narrowDirectory();
    if(directory.empty())
    {
        return out;
    }
    const std::string dtype(jitkc_conv::jitkcDataTypeName(shape.dataType));
    const std::string filt = filterClass(shape);
    for(const std::string atom : {"valu",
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
                                  "wmma125_f32"})
    {
        for(const int64_t av : {0, 1})
        {
            for(const int64_t ko : {1, 3, 4, 8})
            {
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
                        KernelDefinition kernel;
                        kernel.source.kind = hipdnn_plugin_sdk::ingestor::KernelSourceKind::JITKC;
                        kernel.source.sourceFile = "conv_narrow_fwd.jitkcd.json";
                        kernel.metadata = {
                            {"dtype", dtype},
                            {"atom", atom},
                            {"av", av},
                            {"ko", ko},
                            {"filt", filt},
                            {"tile", tile},
                            {"bwd", false},
                            {"cm", cm},
                            {jitkc_conv::AUXILIARIES_FIELD,
                             std::string(
                                 R"({"conv_narrow_prepare":"conv_narrow_prepare.jitkcd.json"})")}};
                        kernel.originDirectory = directory;
                        kernel.treeRoot = directory.parent_path();
                        kernel.name = "conv_narrow_fwd." + atom + "." + tile + ".av"
                                      + std::to_string(av) + ".k" + std::to_string(ko) + ".c"
                                      + std::to_string(cm);
                        out.push_back(kernel);
                    }
                }
            }
        }
    }
    return out;
}

ConvShape conv(int64_t c,
               int64_t k,
               std::vector<int64_t> input,
               std::vector<int64_t> filter,
               const std::vector<int64_t>& pad,
               bool channelsLast,
               int64_t n)
{
    ConvShape shape;
    shape.n = n;
    shape.c = c;
    shape.k = k;
    shape.input = std::move(input);
    shape.filter = std::move(filter);
    shape.prePadding = pad;
    shape.postPadding = pad;
    shape.stride.assign(shape.input.size(), 1);
    shape.dilation.assign(shape.input.size(), 1);
    shape.channelsLast = channelsLast;
    return shape;
}

/// Output-layer heads (K <= 8 < C) in @p channelsLast's layout.
std::vector<ConvShape> shapes(bool channelsLast)
{
    return {conv(32, 3, {21, 37}, {3, 3}, {1, 1}, channelsLast, 2),
            conv(19, 4, {13, 29}, {3, 3}, {1, 1}, channelsLast, 1),
            conv(24, 3, {5, 9, 21}, {3, 3, 3}, {1, 1, 1}, channelsLast, 1),
            conv(32, 1, {150}, {7}, {3}, channelsLast, 2)};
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
    if(narrowDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    const auto pack = narrowFwdPack();
    bool ranValu = false;
    bool ranMatrix = false;
    for(const bool channelsLast : {false, true})
    {
        for(auto shape : shapes(channelsLast))
        {
            shape.dataType = dataTypeOf<T>();
            int64_t taps = 1;
            for(const int64_t f : shape.filter)
            {
                taps *= f;
            }
            // f32 accumulation over C x taps (the original's 1e-6 a term).
            const double accumulation = 1e-6 * static_cast<double>(shape.c * taps);
            const auto kernels = candidates(shape);
            for(const auto& fused : chains())
            {
                SCOPED_TRACE(fused.name + (channelsLast ? " NHWC " : " NCHW ")
                             + std::to_string(shape.input.size()) + "-D K "
                             + std::to_string(shape.k));
                // The first vector-ALU and the first matrix-core UKD the case admits.
                bool valu = false;
                bool matrix = false;
                for(const auto& kernel : kernels)
                {
                    const bool isValu = kernel.getStringMetadata("atom") == "valu";
                    if(isValu ? valu : matrix)
                    {
                        continue;
                    }
                    const auto outcome = runFused<T>(pack, shape, fused, kernel, accumulation);
                    if(outcome == Outcome::NO_JIT)
                    {
                        GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH)";
                    }
                    if(outcome != Outcome::RAN)
                    {
                        continue;
                    }
                    (isValu ? valu : matrix) = true;
                    if(::testing::Test::HasFatalFailure())
                    {
                        return;
                    }
                    if(valu && matrix)
                    {
                        break;
                    }
                }
                EXPECT_TRUE(valu || matrix) << "no UKD admitted the case";
                ranValu = ranValu || valu;
                ranMatrix = ranMatrix || matrix;
            }
        }
    }
    EXPECT_TRUE(ranValu);
    const auto arch = currentDeviceProperties().gcnArchName;
    if(arch.rfind("gfx90a", 0) == 0 || arch.rfind("gfx94", 0) == 0 || arch.rfind("gfx95", 0) == 0)
    {
        EXPECT_TRUE(ranMatrix) << "no matrix-core UKD ran a fused case on " << arch;
    }
}

TEST(TestGpuJitkcConvNarrowFused, Float)
{
    runAll<float>();
}

TEST(TestGpuJitkcConvNarrowFused, Half)
{
    runAll<Half>();
}

TEST(TestGpuJitkcConvNarrowFused, BFloat16)
{
    runAll<BFloat16>();
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
