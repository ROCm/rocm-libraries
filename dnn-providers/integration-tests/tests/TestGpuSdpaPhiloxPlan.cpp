// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Philox dropout (SEM-015) without an rng_dump on the GPU SDPA forward plan: the plan draws the
// mask from the seed, the offset and the probability, so a graph with a seed gives the same
// results, bit for bit, as the explicit-mask graph given the CPU generator's mask and scale
// 1 / (1 - p).

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include <hipdnn_data_sdk/utilities/ShallowTensor.hpp>
#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/PhiloxDropoutMask.hpp>
#include <hipdnn_test_sdk/utilities/PhiloxKnownMasks.hpp>
#include <hipdnn_test_sdk/utilities/SdpaFwdTestGraphs.hpp>
#include <hipdnn_test_sdk/utilities/TestUtilities.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>

#include "harness/gpu-graph-executor/GpuReferenceGraphExecutor.hpp"
#include "harness/gpu-graph-executor/detail/GpuScalarOperand.hpp"

using namespace hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_data_sdk::utilities::Tensor;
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

// The references read INT32 or INT64 seeds and offsets; other types are declined.
TEST(TestGpuSdpaPhiloxPlan, DeclinesASeedOrOffsetThatIsNotInt32OrInt64)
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
            for(const auto& [type, expectApplicable] :
                {std::pair{DataType::INT32, true}, std::pair{DataType::FLOAT, false}})
            {
                const auto graph = UnPackGraph(buffer.GetBufferPointer());
                for(auto& tensor : graph->tensors)
                {
                    if(tensor->uid == tensorUid)
                    {
                        tensor->data_type = type;
                    }
                }
                flatbuffers::FlatBufferBuilder builder;
                builder.Finish(Graph::Pack(builder, graph.get()));
                EXPECT_EQ(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()),
                          expectApplicable)
                    << "uid " << tensorUid << (withDump ? " with a dump" : " without a dump");
            }
        }
    }
}

TEST(TestGpuSdpaPhiloxPlan, DeclinesInvalidOrOverlappingRngDumpLayouts)
{
    auto spec = floatForwardSpec();
    spec.dropoutProbability = P;
    spec.rngDump = true;
    const auto buffer = makeSdpaGraph(spec);
    hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor executor;
    ASSERT_TRUE(executor.isApplicable(buffer.GetBufferPointer(), buffer.GetSize()));

    struct LayoutCase
    {
        const char* name;
        std::vector<int64_t> dims;
        std::vector<int64_t> strides;
    };
    const std::vector<LayoutCase> badLayouts = {
        {"negative stride", {1, 2, 4, 4}, {64, 32, -8, 1}},
        {"zero stride on non-unit axis", {1, 2, 4, 4}, {32, 16, 0, 1}},
        {"overlapping strides", {1, 2, 4, 4}, {16, 4, 4, 1}},
        {"short strides", {1, 2, 4, 4}, {16, 4, 1}},
        {"missing strides", {1, 2, 4, 4}, {}},
    };
    for(const auto& c : badLayouts)
    {
        SCOPED_TRACE(c.name);
        const auto graph = UnPackGraph(buffer.GetBufferPointer());
        for(auto& tensor : graph->tensors)
        {
            if(tensor->uid == static_cast<int64_t>(uid::RNG_DUMP))
            {
                tensor->dims = c.dims;
                tensor->strides = c.strides;
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Graph::Pack(builder, graph.get()));
        EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
    }

    {
        SCOPED_TRACE("zero dim matching Q");
        const auto graph = UnPackGraph(buffer.GetBufferPointer());
        for(auto& tensor : graph->tensors)
        {
            if(tensor->uid == static_cast<int64_t>(uid::Q))
            {
                tensor->dims = {1, 2, 0, 8};
                tensor->strides = {64, 32, 8, 1};
            }
            else if(tensor->uid == static_cast<int64_t>(uid::RNG_DUMP))
            {
                tensor->dims = {1, 2, 0, 4};
                tensor->strides = {32, 16, 4, 1};
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Graph::Pack(builder, graph.get()));
        EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
    }
}

TEST(TestGpuSdpaPhiloxPlan, DrawPhiloxKeepMaskOnDeviceRejectsInvalidDumpStrides)
{
    const auto makeTensor =
        [](int64_t uidVal, DataType type, std::vector<int64_t> dims, std::vector<int64_t> strides) {
            TensorAttributesT attrs;
            attrs.uid = uidVal;
            attrs.data_type = type;
            attrs.dims = std::move(dims);
            attrs.strides = std::move(strides);
            return attrs;
        };
    const auto q = makeTensor(1, DataType::FLOAT, {1, 2, 4, 8}, {64, 32, 8, 1});
    const auto k = makeTensor(2, DataType::FLOAT, {1, 2, 4, 8}, {64, 32, 8, 1});
    const auto seed = makeTensor(3, DataType::INT64, {1}, {1});
    const auto offset = makeTensor(4, DataType::INT64, {1}, {1});
    int64_t seedVal = 0;
    int64_t offsetVal = 0;
    std::vector<float> dumpBuf(64, 0.0F);
    const std::unordered_map<int64_t, void*> pack
        = {{3, &seedVal}, {4, &offsetVal}, {5, dumpBuf.data()}};

    const std::vector<std::pair<const char*, std::vector<int64_t>>> badStrides = {
        {"negative stride", {64, 32, -8, 1}},
        {"zero stride on non-unit axis", {32, 16, 0, 1}},
        {"overlapping strides", {16, 4, 4, 1}},
        {"short strides", {16, 4, 1}},
    };
    for(const auto& [name, strides] : badStrides)
    {
        SCOPED_TRACE(name);
        const PhiloxDrawParams draw{
            seed, offset, 0.0F, makeTensor(5, DataType::FLOAT, {1, 2, 4, 4}, strides)};
        EXPECT_THROW(
            hipdnn_integration_tests::gpu_graph_executor::detail::drawPhiloxKeepMaskOnDevice(
                q, k, draw, pack),
            std::invalid_argument);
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
    const hipdnn_data_sdk::utilities::ShallowTensor<float> strided(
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

namespace
{

struct WideOperandCase
{
    hipdnn_test_sdk::utilities::PhiloxKnownMask known;
    hipdnn_test_sdk::utilities::OperandStorage storage;
    const char* storageName;
};

// The rng_dump the GPU plan writes for a forward graph with `heads` query heads and `kvHeads`
// K and V heads, seeded as `storage` says: a device tensor, a baked value or a host scalar.
std::vector<float> runDeviceDump(const hipdnn_test_sdk::utilities::PhiloxKnownMask& known,
                                 hipdnn_test_sdk::utilities::OperandStorage storage,
                                 int64_t heads,
                                 int64_t kvHeads)
{
    auto spec = floatForwardSpec();
    spec.dropoutProbability = P;
    spec.rngDump = true;
    spec.seedStorage = storage;
    spec.seedValue = known.seed;
    spec.offsetValue = known.offset;
    spec.heads = heads;
    spec.kvHeads = kvHeads;
    const auto graph = makeSdpaGraph(spec);

    const std::vector<int64_t> qDims = {1, heads, 4, 8};
    const std::vector<int64_t> kvDims = {1, kvHeads, 4, 8};
    Tensor<float> q(qDims);
    Tensor<float> k(kvDims);
    Tensor<float> v(kvDims);
    Tensor<float> o(qDims);
    Tensor<float> dump({1, heads, 4, 4});
    Tensor<int64_t> seed({1});
    Tensor<int64_t> offset({1});
    q.fillWithRandomValues(-1.0F, 1.0F, 95);
    k.fillWithRandomValues(-1.0F, 1.0F, 96);
    v.fillWithRandomValues(-1.0F, 1.0F, 97);
    dump.fillWithValue(7.0F);
    seed.fillWithValue(known.seed);
    offset.fillWithValue(known.offset);

    std::unordered_map<int64_t, void*> pack = {{uid::Q, q.memory().deviceData()},
                                               {uid::K, k.memory().deviceData()},
                                               {uid::V, v.memory().deviceData()},
                                               {uid::O, o.memory().deviceData()},
                                               {uid::RNG_DUMP, dump.memory().deviceData()}};
    if(storage == hipdnn_test_sdk::utilities::OperandStorage::TENSOR)
    {
        pack[uid::SEED] = seed.memory().deviceData();
        pack[uid::OFFSET] = offset.memory().deviceData();
    }
    else if(storage == hipdnn_test_sdk::utilities::OperandStorage::RUNTIME_PASS_BY_VALUE)
    {
        pack[uid::SEED] = seed.memory().hostData();
        pack[uid::OFFSET] = offset.memory().hostData();
    }
    hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
    executor.execute(graph.GetBufferPointer(), graph.GetSize(), pack);
    return hostFloats(dump);
}

void expectKnownMask(const std::vector<float>& dump,
                     const hipdnn_test_sdk::utilities::PhiloxKnownMask& known,
                     int64_t heads)
{
    ASSERT_EQ(dump.size(), static_cast<size_t>(heads * 16));
    for(int64_t h = 0; h < heads; ++h)
    {
        for(int64_t i = 0; i < 4; ++i)
        {
            for(int64_t j = 0; j < 4; ++j)
            {
                EXPECT_EQ(dump[static_cast<size_t>(h * 16 + i * 4 + j)],
                          hipdnn_test_sdk::utilities::philoxKnownMaskKeeps(known, h, i, j) ? 1.0F
                                                                                           : 0.0F)
                    << "(" << h << ", " << i << ", " << j << ")";
            }
        }
    }
}

} // namespace

class TestGpuSdpaPhiloxOperandsDevice : public ::testing::TestWithParam<WideOperandCase>
{
};

// Seeds and offsets of 64 bits, stored every way a graph can hold them, draw the masks an
// independent implementation computed (PhiloxKnownMasks.hpp).
TEST_P(TestGpuSdpaPhiloxOperandsDevice, DumpEqualsTheIndependentMask)
{
    SKIP_IF_NO_DEVICES();
    const auto& param = GetParam();
    expectKnownMask(runDeviceDump(param.known, param.storage, 2, 2), param.known, 2);
}

INSTANTIATE_TEST_SUITE_P(,
                         TestGpuSdpaPhiloxOperandsDevice,
                         ::testing::ValuesIn([] {
                             using hipdnn_test_sdk::utilities::OperandStorage;
                             std::vector<WideOperandCase> cases;
                             for(const auto& known : hipdnn_test_sdk::utilities::PHILOX_KNOWN_MASKS)
                             {
                                 cases.push_back({known, OperandStorage::TENSOR, "Tensor"});
                                 cases.push_back({known, OperandStorage::BAKED, "Baked"});
                                 cases.push_back(
                                     {known, OperandStorage::RUNTIME_PASS_BY_VALUE, "PassByValue"});
                             }
                             return cases;
                         }()),
                         [](const ::testing::TestParamInfo<WideOperandCase>& info) {
                             return std::string(info.param.known.name) + info.param.storageName;
                         });

// The mask has the query heads' count: K and V with half the heads draw the [1, 4, 4, 4] mask.
TEST(TestGpuSdpaPhiloxHeadsDevice, MaskHeadsComeFromTheQueryNotFromKAndV)
{
    SKIP_IF_NO_DEVICES();
    for(const auto& known : hipdnn_test_sdk::utilities::PHILOX_KNOWN_MASKS)
    {
        SCOPED_TRACE(known.name);
        expectKnownMask(
            runDeviceDump(known, hipdnn_test_sdk::utilities::OperandStorage::TENSOR, 4, 2),
            known,
            4);
    }
}

TEST(TestGpuSdpaPhiloxPlanDevice, Int32SeedAndOffsetSignExtendAcrossAllStorages)
{
    SKIP_IF_NO_DEVICES();
    using hipdnn_test_sdk::utilities::OperandStorage;
    constexpr int32_t SEED32 = -3;
    constexpr int32_t OFFSET32 = -7;
    const PhiloxMaskShape shape{1, 2, 4, 4};
    std::vector<float> expected(32);
    fillPhiloxKeepMask(expected.data(),
                       static_cast<uint64_t>(static_cast<int64_t>(SEED32)),
                       static_cast<uint64_t>(static_cast<int64_t>(OFFSET32)),
                       P,
                       shape);

    for(const auto storage :
        {OperandStorage::TENSOR, OperandStorage::BAKED, OperandStorage::RUNTIME_PASS_BY_VALUE})
    {
        auto spec = floatForwardSpec();
        spec.dropoutProbability = P;
        spec.rngDump = true;
        spec.seedStorage = storage;
        const auto base = makeSdpaGraph(spec);
        const auto graph = UnPackGraph(base.GetBufferPointer());
        for(auto& tensor : graph->tensors)
        {
            if(tensor->uid == static_cast<int64_t>(uid::SEED))
            {
                tensor->data_type = DataType::INT32;
                if(storage == OperandStorage::BAKED)
                {
                    tensor->value.Set(Int32Value(SEED32));
                }
            }
            else if(tensor->uid == static_cast<int64_t>(uid::OFFSET))
            {
                tensor->data_type = DataType::INT32;
                if(storage == OperandStorage::BAKED)
                {
                    tensor->value.Set(Int32Value(OFFSET32));
                }
            }
        }
        flatbuffers::FlatBufferBuilder builder;
        builder.Finish(Graph::Pack(builder, graph.get()));

        Tensor<float> q(FWD_DIMS);
        Tensor<float> k(FWD_DIMS);
        Tensor<float> v(FWD_DIMS);
        Tensor<float> o(FWD_DIMS);
        Tensor<float> dump(FWD_MASK_DIMS);
        Tensor<int32_t> seed({1});
        Tensor<int32_t> offset({1});
        q.fillWithRandomValues(-1.0F, 1.0F, 95);
        k.fillWithRandomValues(-1.0F, 1.0F, 96);
        v.fillWithRandomValues(-1.0F, 1.0F, 97);
        dump.fillWithValue(7.0F);
        seed.fillWithValue(SEED32);
        offset.fillWithValue(OFFSET32);

        std::unordered_map<int64_t, void*> pack = {{uid::Q, q.memory().deviceData()},
                                                   {uid::K, k.memory().deviceData()},
                                                   {uid::V, v.memory().deviceData()},
                                                   {uid::O, o.memory().deviceData()},
                                                   {uid::RNG_DUMP, dump.memory().deviceData()}};
        if(storage == OperandStorage::TENSOR)
        {
            pack[uid::SEED] = seed.memory().deviceData();
            pack[uid::OFFSET] = offset.memory().deviceData();
        }
        else if(storage == OperandStorage::RUNTIME_PASS_BY_VALUE)
        {
            pack[uid::SEED] = seed.memory().hostData();
            pack[uid::OFFSET] = offset.memory().hostData();
        }
        hipdnn_integration_tests::gpu_graph_executor::GpuReferenceGraphExecutor executor;
        ASSERT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
        executor.execute(builder.GetBufferPointer(), builder.GetSize(), pack);
        EXPECT_EQ(hostFloats(dump), expected);
    }
}
