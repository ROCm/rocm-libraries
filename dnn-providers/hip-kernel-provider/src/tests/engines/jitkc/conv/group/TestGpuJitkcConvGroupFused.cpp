// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <cmath>
#include <cstdint>
#include <cstdlib>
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
#include "engines/jitkc/conv/group/JitkcConvGroupTestSupport.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvGroupFused.cpp
 * @brief jitkc:conv_group_fwd and jitkc:conv_group_fwd_tf32 with a fused pointwise epilogue on the
 *        device, through each engine's own match, plan, workspace query, prepare (JIT of the main
 *        kernel with the fusion request, and its auxiliaries) and launch: bias, scale, residual
 *        (per-element, in the other layout), device and constant scalars, clipped relu and smooth
 *        activations, in f32, f16 and bf16 (three-bf16: f32), channels-last and channels-first,
 *        2-D and 3-D, on a representative config of every form (halo, in-place channels-first,
 *        row streaming, wide, FMA) the device builds and the case admits, against the CPU
 *        convolution in f32 and an f64 chain. A relaunch over a scrambled workspace is
 *        bit-identical. The three-bf16 cases skip on a device that ships no three-bf16 config.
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
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_group_test;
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

/// One representative config of every forward form (TestGpuJitkcConvGroup.cpp's set); a config
/// the device or the case does not take is declined by the kernel matcher.
struct Named
{
    std::string name;
    GroupConfig config;
};

std::vector<Named> configs()
{
    std::vector<Named> out;
    const GroupConfig halo;
    out.push_back({"halo", halo});
    GroupConfig cf = halo;
    cf.cf = 1;
    out.push_back({"halo_cf", cf});
    GroupConfig rows;
    rows.form = "rows";
    rows.th = 32;
    rows.wp = 2;
    rows.cb = 4;
    rows.rs = 1;
    out.push_back({"rows", rows});
    GroupConfig wide;
    wide.form = "wide";
    wide.th = 4;
    wide.wp = 1;
    wide.cb = 0;
    wide.nbi = 2;
    wide.nbo = 2;
    out.push_back({"wide", wide});
    wide.cf = 1;
    out.push_back({"wide_cf", wide});
    for(const int64_t cg : {2, 4, 8, 16})
    {
        GroupConfig fma;
        fma.form = "fma";
        fma.th = 4;
        fma.wp = 0;
        fma.cb = 1;
        fma.cg = cg;
        fma.oc = 4;
        fma.px = 2;
        out.push_back({"fma" + std::to_string(cg), fma});
    }
    return out;
}

/// The wide three-bf16 configs (the TF32 sibling's forms).
std::vector<Named> tf32Configs()
{
    std::vector<Named> out;
    for(const int64_t nbi : {2, 3})
    {
        GroupConfig wide;
        wide.form = "wide";
        wide.th = 4;
        wide.wp = 1;
        wide.cb = 0;
        wide.nbi = nbi;
        wide.nbo = nbi;
        out.push_back({"wide_tf32_" + std::to_string(nbi), wide});
    }
    return out;
}

ConvShape grouped(int64_t c, int64_t groups, std::vector<int64_t> input, bool channelsLast)
{
    ConvShape shape;
    shape.c = c;
    shape.k = c;
    shape.groups = groups;
    shape.input = std::move(input);
    shape.filter.assign(shape.input.size(), 3);
    shape.prePadding.assign(shape.input.size(), 1);
    shape.postPadding.assign(shape.input.size(), 1);
    shape.stride.assign(shape.input.size(), 1);
    shape.dilation.assign(shape.input.size(), 1);
    shape.channelsLast = channelsLast;
    return shape;
}

/// Group widths 4, 8 and 32 (the wide forms), 2-D and 3-D, both layouts.
std::vector<ConvShape> shapes()
{
    return {grouped(64, 16, {9, 21}, true),
            grouped(64, 8, {7, 21}, false),
            grouped(64, 2, {9, 21}, true),
            grouped(48, 2, {7, 15}, false),
            grouped(32, 8, {4, 7, 19}, true)};
}

/// The outcome of one fused run.
enum class Outcome
{
    RAN,
    DECLINED, ///< the engine's kernel matcher declined the UKD for the fused graph
    NO_JIT, ///< the compile is unavailable here (skip)
};

/// Runs @p fused on @p shapeIn with @p kernel through @p pack, against the f32 CPU convolution and
/// an f64 chain: @p accumulation bounds the convolution's accumulation error.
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

/// Runs every chain on every config of @p named that serves a case, counting the runs in @p ran.
template <typename T>
void runConfigs(const std::string& engine, const std::vector<Named>& named, bool tf32, int& ran)
{
    const auto pack = groupPack(engine);
    const std::string dtype(jitkc_conv::jitkcDataTypeName(dataTypeOf<T>()));
    for(const auto& shape : shapes())
    {
        // The three-bf16 sibling's graph match serves wide groups only (JitkcConvGroup.cpp, Tf32Fwd):
        // 16 < channels a group <= 64, a multiple of 8.
        const int64_t cg = shape.c / shape.groups;
        if(tf32 && !(cg > 16 && cg <= 64 && cg % 8 == 0))
        {
            continue;
        }
        const int64_t t = shape.filter.size() == 3 ? shape.filter[0] : 1;
        int64_t taps = 1;
        for(const int64_t f : shape.filter)
        {
            taps *= f;
        }
        // Three-bf16 multiplies about 2^-16 apart from fp32 per product.
        const double accumulation
            = (tf32 ? 4e-5 : 1e-6) * static_cast<double>(shape.c / shape.groups * taps);
        for(const auto& config : named)
        {
            const auto kernel = groupKernel(
                engine, groupKnobs("fwd", dtype, config.config, t, shape.stride.back(), 1, tf32));
            for(const auto& fused : chains())
            {
                SCOPED_TRACE(engine + " " + config.name + " " + fused.name + " cg "
                             + std::to_string(shape.c / shape.groups)
                             + (shape.channelsLast ? " channels-last" : " channels-first"));
                const auto outcome = runFused<T>(pack, shape, fused, kernel, accumulation);
                if(outcome == Outcome::NO_JIT)
                {
                    GTEST_SKIP() << "JIT unavailable here (set JITKC_WORKER_PATH)";
                }
                if(outcome == Outcome::DECLINED)
                {
                    break; // the config does not serve the case: no chain changes that
                }
                ++ran;
                if(::testing::Test::HasFatalFailure())
                {
                    return;
                }
            }
        }
    }
}

template <typename T>
void runAll()
{
    SKIP_IF_NO_DEVICES();
    if(groupDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    int ran = 0;
    runConfigs<T>("conv_group_fwd", configs(), false, ran);
    if(::testing::Test::IsSkipped())
    {
        return;
    }
    // Every case has a form on every matrix-core device for every dtype, and fp32 has the FMA
    // form everywhere.
    const auto arch = currentDeviceProperties().gcnArchName;
    const bool matrix = arch.rfind("gfx90a", 0) == 0 || arch.rfind("gfx94", 0) == 0
                        || arch.rfind("gfx95", 0) == 0 || arch.rfind("gfx11", 0) == 0
                        || arch.rfind("gfx12", 0) == 0;
    if(matrix || dataTypeOf<T>() == DataType::FLOAT)
    {
        EXPECT_GT(ran, 0) << "no config ran a fused case on " << arch;
    }
}

TEST(TestGpuJitkcConvGroupFused, Float)
{
    runAll<float>();
}

TEST(TestGpuJitkcConvGroupFused, Half)
{
    runAll<Half>();
}

TEST(TestGpuJitkcConvGroupFused, BFloat16)
{
    runAll<BFloat16>();
}

/// The three-bf16 sibling on f32 graphs, where the device ships its configs.
TEST(TestGpuJitkcConvGroupFused, Tf32)
{
    SKIP_IF_NO_DEVICES();
    if(groupDirectory().empty())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    int ran = 0;
    runConfigs<float>("conv_group_fwd_tf32", tf32Configs(), true, ran);
    if(!::testing::Test::IsSkipped() && ran == 0)
    {
        GTEST_SKIP() << "no three-bf16 config serves these cases on "
                     << currentDeviceProperties().gcnArchName;
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENGINE_JITKC
