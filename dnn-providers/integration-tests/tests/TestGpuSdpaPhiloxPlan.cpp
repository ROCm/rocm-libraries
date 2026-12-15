// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Philox dropout (SEM-015) without an rng_dump on the GPU SDPA plans: the plan draws the mask from
// the seed, the offset and the probability, so a graph with a seed gives the same results, bit for
// bit, as the explicit-mask graph given the CPU generator's mask, scale 1 / (1 - p) and, in the
// backward, scale_inv 1 - p.

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

#include <hipdnn_data_sdk/utilities/ShallowTensor.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/PhiloxDropoutMask.hpp>
#include <hipdnn_test_sdk/utilities/SdpaFwdTestGraphs.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>

#include "SdpaBwdGraphTestUtils.hpp"
#include "harness/gpu-graph-executor/GpuReferenceGraphExecutor.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_integration_tests::testing_support::makeRawSdpaBwdGraph;
using hipdnn_integration_tests::testing_support::RawBwdSpec;
using hipdnn_test_sdk::utilities::fillPhiloxKeepMask;
using hipdnn_test_sdk::utilities::PhiloxMaskShape;
using hipdnn_test_sdk::utilities::sdpa_graph_test::makeSdpaGraph;
using hipdnn_test_sdk::utilities::sdpa_graph_test::SdpaGraphSpec;
namespace uid = hipdnn_test_sdk::utilities::sdpa_graph_test;

namespace
{

constexpr float P = 0.25F;
constexpr uint64_t SEED = 1234;
constexpr uint64_t OFFSET = 12;

std::vector<float> hostFloats(Tensor<float>& tensor)
{
    tensor.memory().markDeviceModified();
    const auto* data = tensor.memory().hostData();
    return {data, data + tensor.elementCount()};
}

SdpaGraphSpec floatForwardSpec()
{
    SdpaGraphSpec spec;
    spec.fp8Type = DataType::FLOAT;
    spec.oType = DataType::FLOAT;
    spec.descales = 0;
    return spec;
}

const std::vector<int64_t> FWD_DIMS = {1, 2, 4, 8};
const std::vector<int64_t> FWD_MASK_DIMS = {1, 2, 4, 4};

// O of the forward graph `spec` on the GPU executor; `extras` binds the dropout operands.
std::vector<float> runForward(const SdpaGraphSpec& spec,
                              const std::unordered_map<int64_t, void*>& extras)
{
    const auto graph = makeSdpaGraph(spec);
    Tensor<float> q(FWD_DIMS);
    Tensor<float> k(FWD_DIMS);
    Tensor<float> v(FWD_DIMS);
    Tensor<float> o(FWD_DIMS);
    q.fillWithRandomValues(-1.0F, 1.0F, 71);
    k.fillWithRandomValues(-1.0F, 1.0F, 72);
    v.fillWithRandomValues(-1.0F, 1.0F, 73);
    o.fillWithValue(std::numeric_limits<float>::quiet_NaN());
    std::unordered_map<int64_t, void*> pack = {{uid::Q, q.memory().deviceData()},
                                               {uid::K, k.memory().deviceData()},
                                               {uid::V, v.memory().deviceData()},
                                               {uid::O, o.memory().deviceData()}};
    pack.insert(extras.begin(), extras.end());
    hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
    executor.execute(graph.GetBufferPointer(), graph.GetSize(), pack);
    return hostFloats(o);
}

} // namespace

TEST(TestGpuSdpaPhiloxPlanDevice, ForwardWithASeedEqualsTheExplicitMaskOfTheCpuGenerator)
{
    SKIP_IF_NO_DEVICES();
    Tensor<int64_t> seed({1});
    Tensor<int64_t> offset({1});
    seed.fillWithValue(static_cast<int64_t>(SEED));
    offset.fillWithValue(static_cast<int64_t>(OFFSET));

    auto philoxSpec = floatForwardSpec();
    philoxSpec.dropoutProbability = P;
    const auto philox = runForward(
        philoxSpec,
        {{uid::SEED, seed.memory().deviceData()}, {uid::OFFSET, offset.memory().deviceData()}});

    Tensor<float> mask(FWD_MASK_DIMS);
    fillPhiloxKeepMask(mask.memory().hostData(),
                       SEED,
                       OFFSET,
                       P,
                       PhiloxMaskShape{FWD_DIMS[0], FWD_DIMS[1], FWD_DIMS[2], FWD_MASK_DIMS[3]});
    Tensor<float> scale({1});
    scale.fillWithValue(1.0F / (1.0F - P));
    auto explicitSpec = floatForwardSpec();
    explicitSpec.dropout = true;
    const auto explicitMask = runForward(explicitSpec,
                                         {{uid::DROPOUT_MASK, mask.memory().deviceData()},
                                          {uid::DROPOUT_SCALE, scale.memory().deviceData()}});
    const auto noDropout = runForward(floatForwardSpec(), {});

    EXPECT_EQ(philox, explicitMask);
    EXPECT_NE(philox, noDropout);
}

TEST(TestGpuSdpaPhiloxPlanDevice, ForwardDrawsADifferentMaskForADifferentSeedAndOffset)
{
    SKIP_IF_NO_DEVICES();
    const auto run = [](int64_t seedValue, int64_t offsetValue) {
        Tensor<int64_t> seed({1});
        Tensor<int64_t> offset({1});
        seed.fillWithValue(seedValue);
        offset.fillWithValue(offsetValue);
        auto spec = floatForwardSpec();
        spec.dropoutProbability = P;
        return runForward(
            spec,
            {{uid::SEED, seed.memory().deviceData()}, {uid::OFFSET, offset.memory().deviceData()}});
    };
    const auto base = run(static_cast<int64_t>(SEED), static_cast<int64_t>(OFFSET));
    EXPECT_EQ(run(static_cast<int64_t>(SEED), static_cast<int64_t>(OFFSET)), base);
    EXPECT_NE(run(static_cast<int64_t>(SEED) + 1, static_cast<int64_t>(OFFSET)), base);
    EXPECT_NE(run(static_cast<int64_t>(SEED), static_cast<int64_t>(OFFSET) + 1), base);
}

// A forward graph with an rng_dump: the GPU plan writes the mask it drew into the dump, whatever
// the dump held, and the dump equals the CPU executor's and the CPU generator's, bit for bit.
TEST(TestGpuSdpaPhiloxPlanDevice, ForwardDumpEqualsTheCpuDumpBitForBit)
{
    SKIP_IF_NO_DEVICES();
    Tensor<int64_t> seed({1});
    Tensor<int64_t> offset({1});
    seed.fillWithValue(static_cast<int64_t>(SEED));
    offset.fillWithValue(static_cast<int64_t>(OFFSET));
    auto spec = floatForwardSpec();
    spec.dropoutProbability = P;
    spec.rngDump = true;

    Tensor<float> gpuDump(FWD_MASK_DIMS);
    gpuDump.fillWithValue(7.0F);
    runForward(spec,
               {{uid::SEED, seed.memory().deviceData()},
                {uid::OFFSET, offset.memory().deviceData()},
                {uid::RNG_DUMP, gpuDump.memory().deviceData()}});
    gpuDump.memory().markDeviceModified();

    const auto graph = makeSdpaGraph(spec);
    Tensor<float> q(FWD_DIMS);
    Tensor<float> k(FWD_DIMS);
    Tensor<float> v(FWD_DIMS);
    Tensor<float> o(FWD_DIMS);
    Tensor<float> cpuDump(FWD_MASK_DIMS);
    q.fillWithRandomValues(-1.0F, 1.0F, 71);
    k.fillWithRandomValues(-1.0F, 1.0F, 72);
    v.fillWithRandomValues(-1.0F, 1.0F, 73);
    cpuDump.fillWithValue(7.0F);
    const std::unordered_map<int64_t, void*> hostPack
        = {{uid::Q, q.memory().hostData()},
           {uid::K, k.memory().hostData()},
           {uid::V, v.memory().hostData()},
           {uid::O, o.memory().hostData()},
           {uid::SEED, seed.memory().hostData()},
           {uid::OFFSET, offset.memory().hostData()},
           {uid::RNG_DUMP, cpuDump.memory().hostData()}};
    hipdnn_test_sdk::utilities::CpuReferenceGraphExecutor().execute(
        graph.GetBufferPointer(), graph.GetSize(), hostPack);

    Tensor<float> generated(FWD_MASK_DIMS);
    fillPhiloxKeepMask(generated.memory().hostData(),
                       SEED,
                       OFFSET,
                       P,
                       PhiloxMaskShape{FWD_DIMS[0], FWD_DIMS[1], FWD_DIMS[2], FWD_MASK_DIMS[3]});
    for(size_t i = 0; i < gpuDump.elementCount(); ++i)
    {
        ASSERT_EQ(gpuDump.memory().hostData()[i], cpuDump.memory().hostData()[i])
            << "rng_dump element " << i;
        ASSERT_EQ(gpuDump.memory().hostData()[i], generated.memory().hostData()[i])
            << "rng_dump element " << i;
    }
}

// The key extent 9 is not a multiple of 4, so a row holds three counters and a mask drawn with
// another row stride differs.
TEST(TestGpuSdpaPhiloxPlanDevice, BackwardWithASeedEqualsTheExplicitMaskOfTheCpuGenerator)
{
    SKIP_IF_NO_DEVICES();
    constexpr int64_t HEAD_DIM = 8;
    RawBwdSpec base;
    base.io = DataType::FLOAT;
    base.bias = false;
    base.dBias = false;
    const std::vector<int64_t> qDims = {1, base.heads, base.seqQ, HEAD_DIM};
    const std::vector<int64_t> kvDims = {1, base.heads, base.seqKv, HEAD_DIM};
    const std::vector<int64_t> maskDims = {1, base.heads, base.seqQ, base.seqKv};

    Tensor<float> q(qDims);
    Tensor<float> k(kvDims);
    Tensor<float> v(kvDims);
    Tensor<float> o(qDims);
    Tensor<float> dO(qDims);
    Tensor<float> stats({1, base.heads, base.seqQ});
    q.fillWithRandomValues(-1.0F, 1.0F, 81);
    k.fillWithRandomValues(-1.0F, 1.0F, 82);
    v.fillWithRandomValues(-1.0F, 1.0F, 83);
    o.fillWithRandomValues(-1.0F, 1.0F, 84);
    dO.fillWithRandomValues(-1.0F, 1.0F, 85);
    stats.fillWithRandomValues(0.5F, 1.5F, 86);

    Tensor<float> mask(maskDims);
    fillPhiloxKeepMask(mask.memory().hostData(),
                       SEED,
                       OFFSET,
                       P,
                       PhiloxMaskShape{1, base.heads, base.seqQ, base.seqKv});
    Tensor<float> scale({1});
    Tensor<float> scaleInv({1});
    scale.fillWithValue(1.0F / (1.0F - P));
    scaleInv.fillWithValue(1.0F - P);
    Tensor<int64_t> seed({1});
    Tensor<int64_t> offset({1});
    seed.fillWithValue(static_cast<int64_t>(SEED));
    offset.fillWithValue(static_cast<int64_t>(OFFSET));

    const auto run = [&](const RawBwdSpec& spec, const std::unordered_map<int64_t, void*>& extras) {
        const auto graph = makeRawSdpaBwdGraph(spec);
        Tensor<float> dQ(qDims);
        Tensor<float> dK(kvDims);
        Tensor<float> dV(kvDims);
        for(auto* t : {&dQ, &dK, &dV})
        {
            t->fillWithValue(std::numeric_limits<float>::quiet_NaN());
        }
        std::unordered_map<int64_t, void*> variantPack{{1, q.memory().deviceData()},
                                                       {2, k.memory().deviceData()},
                                                       {3, v.memory().deviceData()},
                                                       {4, o.memory().deviceData()},
                                                       {5, dO.memory().deviceData()},
                                                       {6, stats.memory().deviceData()},
                                                       {7, dQ.memory().deviceData()},
                                                       {8, dK.memory().deviceData()},
                                                       {9, dV.memory().deviceData()}};
        variantPack.insert(extras.begin(), extras.end());
        hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor executor;
        EXPECT_TRUE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
        executor.execute(graph.GetBufferPointer(), graph.GetSize(), variantPack);
        std::vector<float> gradients;
        for(auto* t : {&dQ, &dK, &dV})
        {
            const auto values = hostFloats(*t);
            gradients.insert(gradients.end(), values.begin(), values.end());
        }
        return gradients;
    };

    auto philoxSpec = base;
    philoxSpec.dropout = P;
    philoxSpec.seedAndOffset = true;
    const auto philox
        = run(philoxSpec, {{18, seed.memory().deviceData()}, {19, offset.memory().deviceData()}});

    auto explicitSpec = base;
    explicitSpec.dropoutMask = true;
    explicitSpec.dropoutScaleInvDims = std::vector<int64_t>{1};
    const auto explicitMask = run(explicitSpec,
                                  {{12, mask.memory().deviceData()},
                                   {13, scale.memory().deviceData()},
                                   {14, scaleInv.memory().deviceData()}});
    const auto noDropout = run(base, {});

    EXPECT_EQ(philox, explicitMask);
    EXPECT_NE(philox, noDropout);
}

// The references read INT64 seeds and offsets; another type is declined.
TEST(TestGpuSdpaPhiloxPlan, DeclinesASeedOrOffsetThatIsNotInt64)
{
    for(const bool withDump : {false, true})
    {
        auto spec = floatForwardSpec();
        spec.dropoutProbability = P;
        spec.rngDump = withDump;
        const auto buffer = makeSdpaGraph(spec);
        hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor executor;
        ASSERT_TRUE(executor.isApplicable(buffer.GetBufferPointer(), buffer.GetSize()));

        for(const auto tensorUid :
            {static_cast<int64_t>(uid::SEED), static_cast<int64_t>(uid::OFFSET)})
        {
            const auto graph = UnPackGraph(buffer.GetBufferPointer());
            for(auto& tensor : graph->tensors)
            {
                if(tensor->uid == tensorUid)
                {
                    tensor->data_type = DataType::INT32;
                }
            }
            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Graph::Pack(builder, graph.get()));
            EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()))
                << "uid " << tensorUid << (withDump ? " with a dump" : " without a dump");
        }
    }
}

// A dump with padded rows (row stride 8 over 4 keys, head stride 32): the plan writes the mask at
// the dump's strides and leaves the padding alone.
TEST(TestGpuSdpaPhiloxPlanDevice, ForwardDumpHonoursTheDumpsStrides)
{
    SKIP_IF_NO_DEVICES();
    auto spec = floatForwardSpec();
    spec.dropoutProbability = P;
    spec.rngDump = true;
    const std::vector<int64_t> dumpStrides = {64, 32, 8, 1};
    const auto buffer = makeSdpaGraph(spec);
    const auto graph = UnPackGraph(buffer.GetBufferPointer());
    for(auto& tensor : graph->tensors)
    {
        if(tensor->uid == static_cast<int64_t>(uid::RNG_DUMP))
        {
            tensor->strides = dumpStrides;
        }
    }
    flatbuffers::FlatBufferBuilder builder;
    builder.Finish(Graph::Pack(builder, graph.get()));

    Tensor<float> q(FWD_DIMS);
    Tensor<float> k(FWD_DIMS);
    Tensor<float> v(FWD_DIMS);
    Tensor<float> o(FWD_DIMS);
    Tensor<float> dump({64});
    Tensor<int64_t> seed({1});
    Tensor<int64_t> offset({1});
    q.fillWithRandomValues(-1.0F, 1.0F, 71);
    k.fillWithRandomValues(-1.0F, 1.0F, 72);
    v.fillWithRandomValues(-1.0F, 1.0F, 73);
    dump.fillWithValue(7.0F);
    seed.fillWithValue(static_cast<int64_t>(SEED));
    offset.fillWithValue(static_cast<int64_t>(OFFSET));
    const std::unordered_map<int64_t, void*> pack = {{uid::Q, q.memory().deviceData()},
                                                     {uid::K, k.memory().deviceData()},
                                                     {uid::V, v.memory().deviceData()},
                                                     {uid::O, o.memory().deviceData()},
                                                     {uid::SEED, seed.memory().deviceData()},
                                                     {uid::OFFSET, offset.memory().deviceData()},
                                                     {uid::RNG_DUMP, dump.memory().deviceData()}};
    hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor executor;
    ASSERT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
    executor.execute(builder.GetBufferPointer(), builder.GetSize(), pack);
    dump.memory().markDeviceModified();

    Tensor<float> generated(FWD_MASK_DIMS);
    fillPhiloxKeepMask(generated.memory().hostData(),
                       SEED,
                       OFFSET,
                       P,
                       PhiloxMaskShape{FWD_DIMS[0], FWD_DIMS[1], FWD_DIMS[2], FWD_MASK_DIMS[3]});
    hipdnn_data_sdk::utilities::ShallowTensor<float> strided(
        dump.memory().hostData(), FWD_MASK_DIMS, dumpStrides);
    for(int64_t h = 0; h < 2; ++h)
    {
        for(int64_t i = 0; i < 4; ++i)
        {
            for(int64_t j = 0; j < 4; ++j)
            {
                ASSERT_EQ(strided.getHostValue(0, h, i, j), generated.getHostValue(0, h, i, j))
                    << "h=" << h << " i=" << i << " j=" << j;
            }
        }
    }
    EXPECT_EQ(dump.memory().hostData()[4], 7.0F) << "padding is untouched";
}
