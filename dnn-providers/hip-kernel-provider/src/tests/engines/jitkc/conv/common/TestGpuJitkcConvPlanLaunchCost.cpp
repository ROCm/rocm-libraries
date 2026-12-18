// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENGINE_JITKC)

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_plugin_sdk/PluginException.hpp>

#include "core/Handle.hpp"
#include "engines/jitkc/conv/common/JitkcConvEngine.hpp"
#include "engines/jitkc/conv/common/JitkcConvEpilogueTestGraphs.hpp"
#include "engines/jitkc/conv/common/JitkcConvPlanTestSpec.hpp"
#include "engines/jitkc/conv/common/JitkcConvTestGraphs.hpp"
#include "engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestGpuJitkcConvPlanLaunchCost.cpp
 * @brief The host cost of a jitkc conv launch: the kernel arguments packed once at prepare and
 *        written per launch (JitkcKernargBlock), against packing them by name every launch (a
 *        jitkcArgs of every value, then jitkcArtifactPackKernargs). One fused naive forward plan
 *        (bias, a runtime scale, a residual, relu: about 40 kernel arguments) is timed both
 *        ways, the argument build alone and the full enqueue, as the median of batches. Both
 *        ways are checked to produce the same y. The argument build must be faster; the
 *        enqueue times are reported, not checked (HIP's own launch cost dominates them).
 */
namespace
{

using namespace hip_kernel_provider;
using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing::jitkc_conv_epilogue_test;
using hipdnn_data_sdk::utilities::Tensor;
using jitkc_conv_test::W_UID;
using jitkc_conv_test::X_UID;
using Clock = std::chrono::steady_clock;

PackSymbols naiveForwardPack()
{
    return {"jitkc:conv_naive_fwd",
            "jitkc.conv_naive_fwd.graph_match",
            "",
            "jitkc.conv_naive_fwd.kernel_match",
            "jitkc.conv_naive_fwd.score",
            "jitkc.conv_naive_fwd.dispatch",
            "jitkc_conv.x.uid",
            "jitkc_conv.w.uid",
            "jitkc_conv.y.uid"};
}

/// Per-launch nanoseconds of @p body (run @p perBatch times a batch), the median of batches;
/// @p between runs after each batch, untimed.
template <typename Body, typename Between>
double medianNanoseconds(int batches, int perBatch, Body&& body, Between&& between)
{
    std::vector<double> samples;
    for(int b = 0; b < batches; ++b)
    {
        const auto start = Clock::now();
        for(int i = 0; i < perBatch; ++i)
        {
            body();
        }
        const auto stop = Clock::now();
        between();
        samples.push_back(std::chrono::duration<double, std::nano>(stop - start).count()
                          / perBatch);
    }
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

/// The arguments of @p step packed by name, as a launch did before the template: a jitkcArgs
/// of every value, the size query and the pack, the argument offsets, the parameter array.
struct NamedPack
{
    std::vector<uint8_t> bytes;
    std::vector<void*> params;
};

NamedPack packByName(const jitkc_conv::PreparedConvLaunch& step,
                     const jitkc_conv::ConvProblem& problem,
                     const jitkc_conv::WorkspaceLayout& layout,
                     const std::vector<hipdnnPluginDeviceBuffer_t>& buffers)
{
    const auto* deviceBuffers = buffers.data();
    const auto count = static_cast<uint32_t>(buffers.size());
    const auto args = jitkc_conv::launchArgs(problem, step.launch);
    for(const auto& binding : step.pointers)
    {
        jitkcArgsSetPtr(
            args.get(),
            binding.param.c_str(),
            jitkc_conv::boundPointer(binding, problem, layout, deviceBuffers, count, nullptr));
    }
    if(step.takesEpilogue)
    {
        const auto& epilogue = problem.epilogue;
        const auto pointers = jitkc_conv::epiloguePointerParams(epilogue);
        for(size_t i = 0; i < pointers.size(); ++i)
        {
            jitkcArgsSetPtr(
                args.get(),
                pointers[i].c_str(),
                hipdnn_plugin_sdk::findDeviceBuffer(epilogue.operands[i].uid, deviceBuffers, count)
                    .ptr);
        }
        jitkc_conv::bindEpilogueFixedArgs(epilogue, jitkc_conv::EpilogueHook{}, *args);
        for(const size_t index : jitkc_conv::epilogueRuntimeScalars(epilogue))
        {
            jitkcArgsSetFloat(args.get(),
                              jitkc_conv::epilogueScalarParam(index).c_str(),
                              static_cast<double>(jitkc_conv::epilogueScalarValue(
                                  epilogue.scalars[index], deviceBuffers, count)));
        }
    }
    NamedPack pack;
    size_t size = 0;
    jitkcArtifactPackKernargs(step.jit.artifact.get(), args.get(), nullptr, 0, &size, nullptr);
    pack.bytes.resize(size);
    jitkcArtifactPackKernargs(
        step.jit.artifact.get(), args.get(), pack.bytes.data(), size, &size, nullptr);
    size_t offsets = 0;
    jitkcArtifactArgOffsets(step.jit.artifact.get(), nullptr, 0, &offsets);
    std::vector<uint32_t> at(offsets);
    jitkcArtifactArgOffsets(step.jit.artifact.get(), at.data(), at.size(), &offsets);
    pack.params.resize(offsets);
    for(size_t i = 0; i < offsets; ++i)
    {
        pack.params[i] = pack.bytes.data() + at[i];
    }
    return pack;
}

TEST(TestGpuJitkcConvPlanLaunchCost, PackedOnceBeatsPackingByNameEveryLaunch)
{
    const auto kernel = jitkc_conv_plan_test::naiveForwardKernel("f32");
    if(!kernel.has_value())
    {
        GTEST_SKIP() << "the jitkc source tree is not beside this binary";
    }
    ConvShape shape;
    shape.channelsLast = true;
    auto runtimeScale = binary(PointwiseMode::MUL, OperandKind::RUNTIME);
    runtimeScale.value = 1.5F;
    const std::vector<Step> steps{bias(), runtimeScale, residual(), relu()};
    auto spec = fusedSpecFor(shape, steps);
    const GraphFixture fixture(buildFusedGraph(spec), currentDeviceProperties());
    const auto pack = naiveForwardPack();
    const auto bound = matchesGraph(pack, fixture.context());
    ASSERT_TRUE(bound.has_value());
    ASSERT_TRUE(matchesKernel(pack, fixture.context(), *kernel, *bound));
    const auto& handler = dispatchHandler(pack);
    std::unique_ptr<hipdnn_plugin_sdk::ingestor::PreparedDispatch> prepared;
    try
    {
        prepared = handler.prepare(fixture.context(), *bound, *kernel);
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
    const auto& dispatch = dynamic_cast<const jitkc_conv::PreparedJitkcConvKernel&>(*prepared);
    ASSERT_EQ(dispatch.launches().size(), 1u);
    const auto& step = dispatch.launches().front();
    ASSERT_TRUE(step.takesEpilogue);

    const TensorSpec& outSpec = spec.tensors.back().tensor;
    Tensor<float> x(spec.conv.x.dims, spec.conv.x.strides);
    Tensor<float> w(spec.conv.w.dims, spec.conv.w.strides);
    Tensor<float> y(outSpec.dims, outSpec.strides);
    Tensor<float> yByName(outSpec.dims, outSpec.strides);
    x.fillTensorWithRandomValues(-1.0f, 1.0f, 11);
    w.fillTensorWithRandomValues(-1.0f, 1.0f, 12);
    std::vector<hipdnnPluginDeviceBuffer_t> buffers{
        hipdnnPluginDeviceBuffer_t{X_UID, x.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{W_UID, w.rawDeviceData()},
        hipdnnPluginDeviceBuffer_t{spec.tensors.back().uid, y.rawDeviceData()}};
    std::vector<std::unique_ptr<Tensor<float>>> operands;
    float runtimeValue = 1.5F;
    for(size_t i = 0; i < steps.size(); ++i)
    {
        const auto kind = steps[i].operand;
        if(kind == OperandKind::PER_CHANNEL || kind == OperandKind::PER_ELEMENT)
        {
            const auto& entry = entryOf(spec, operandUid(i));
            operands.push_back(
                std::make_unique<Tensor<float>>(entry.tensor.dims, entry.tensor.strides));
            operands.back()->fillTensorWithRandomValues(-1.0f, 1.0f, 20 + static_cast<unsigned>(i));
            buffers.push_back({operandUid(i), operands.back()->rawDeviceData()});
        }
        if(kind == OperandKind::RUNTIME)
        {
            buffers.push_back({operandUid(i), &runtimeValue});
        }
    }
    std::vector<hipdnnPluginDeviceBuffer_t> byNameBuffers = buffers;
    byNameBuffers[2].ptr = yByName.rawDeviceData();

    const Handle handle;
    auto* const stream = handle.getStream();
    const auto launchPacked = [&] {
        handler.launch(
            handle, *prepared, buffers.data(), static_cast<uint32_t>(buffers.size()), nullptr);
    };
    const auto launchByName = [&] {
        auto named = packByName(step, dispatch.problem(), dispatch.workspace(), byNameBuffers);
        step.jit.code.kernelForStream(stream).launchWithParams(stream, named.params.data());
    };

    // Both ways write the same y.
    launchPacked();
    launchByName();
    ASSERT_EQ(hipStreamSynchronize(stream), hipSuccess);
    y.markDeviceModified();
    yByName.markDeviceModified();
    EXPECT_EQ(std::memcmp(y.rawHostData(), yByName.rawHostData(), y.elementSpace() * sizeof(float)),
              0);

    // The argument build alone: no launch.
    const auto buildPacked = [&] {
        JitkcKernargBlock block(step.kernargs);
        size_t slot = 0;
        for(const auto& binding : step.pointers)
        {
            block.setPointer(slot++,
                             jitkc_conv::boundPointer(binding,
                                                      dispatch.problem(),
                                                      dispatch.workspace(),
                                                      buffers.data(),
                                                      static_cast<uint32_t>(buffers.size()),
                                                      nullptr));
        }
        for(const auto& operand : dispatch.problem().epilogue.operands)
        {
            block.setPointer(slot++,
                             hipdnn_plugin_sdk::findDeviceBuffer(
                                 operand.uid, buffers.data(), static_cast<uint32_t>(buffers.size()))
                                 .ptr);
        }
        for(size_t i = 0; i < step.runtimeScalars.size(); ++i)
        {
            block.setF32(i,
                         jitkc_conv::epilogueScalarValue(
                             dispatch.problem().epilogue.scalars[step.runtimeScalars[i]],
                             buffers.data(),
                             static_cast<uint32_t>(buffers.size())));
        }
        const volatile uint8_t sink = block.data()[0];
        static_cast<void>(sink);
    };
    const auto buildByName = [&] {
        const auto named
            = packByName(step, dispatch.problem(), dispatch.workspace(), byNameBuffers);
        const volatile uint8_t sink = named.bytes[0];
        static_cast<void>(sink);
    };
    constexpr int BATCHES = 21;
    const auto nothing = [] {};
    const double buildPackedNs = medianNanoseconds(BATCHES, 2000, buildPacked, nothing);
    const double buildByNameNs = medianNanoseconds(BATCHES, 2000, buildByName, nothing);

    // The full enqueue; the stream drains between batches, untimed.
    const auto drain = [&] { static_cast<void>(hipStreamSynchronize(stream)); };
    const double launchPackedNs = medianNanoseconds(BATCHES, 100, launchPacked, drain);
    const double launchByNameNs = medianNanoseconds(BATCHES, 100, launchByName, drain);

    const size_t argumentCount = step.kernargs.argumentOffsets().size();
    std::cout << "[launch cost] " << argumentCount << " kernel arguments, "
              << step.kernargs.bytes().size() << " bytes\n"
              << "[launch cost] argument build: packed once " << buildPackedNs << " ns, by name "
              << buildByNameNs << " ns\n"
              << "[launch cost] enqueue: packed once " << launchPackedNs << " ns, by name "
              << launchByNameNs << " ns\n";
    RecordProperty("arguments", static_cast<int>(argumentCount));
    RecordProperty("build_packed_ns", std::to_string(buildPackedNs));
    RecordProperty("build_by_name_ns", std::to_string(buildByNameNs));
    RecordProperty("enqueue_packed_ns", std::to_string(launchPackedNs));
    RecordProperty("enqueue_by_name_ns", std::to_string(launchByNameNs));
    EXPECT_LT(buildPackedNs, buildByNameNs);
}

} // namespace

#endif
