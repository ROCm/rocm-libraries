// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// The Philox draw of the CPU SDPA forward plan for seeds and offsets of 64 bits, stored as a
// tensor, baked into the graph or passed by value, and for grouped-query heads: the rng_dump is
// compared with keep masks an independent implementation computed (PhiloxKnownMasks.hpp).

#include <gtest/gtest.h>

#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

#include <hipdnn_data_sdk/utilities/Tensor.hpp>
#include <hipdnn_flatbuffers_sdk/data_objects/graph_generated.h>
#include <hipdnn_test_sdk/utilities/PhiloxDropoutMask.hpp>
#include <hipdnn_test_sdk/utilities/PhiloxKnownMasks.hpp>
#include <hipdnn_test_sdk/utilities/SdpaFwdTestGraphs.hpp>
#include <hipdnn_test_sdk/utilities/cpu_graph_executor/CpuReferenceGraphExecutor.hpp>

using namespace hipdnn_flatbuffers_sdk::data_objects;
using hipdnn_data_sdk::utilities::Tensor;
using hipdnn_test_sdk::utilities::CpuReferenceGraphExecutor;
using hipdnn_test_sdk::utilities::OperandStorage;
using hipdnn_test_sdk::utilities::PHILOX_KNOWN_MASKS;
using hipdnn_test_sdk::utilities::PhiloxKnownMask;
using hipdnn_test_sdk::utilities::philoxKnownMaskKeeps;
using hipdnn_test_sdk::utilities::sdpa_graph_test::makeSdpaGraph;
using hipdnn_test_sdk::utilities::sdpa_graph_test::SdpaGraphSpec;
namespace uid = hipdnn_test_sdk::utilities::sdpa_graph_test;

namespace
{

constexpr float P = 0.25F;

SdpaGraphSpec philoxSpec(const PhiloxKnownMask& known, OperandStorage storage)
{
    SdpaGraphSpec spec;
    spec.fp8Type = DataType::FLOAT;
    spec.oType = DataType::FLOAT;
    spec.descales = 0;
    spec.dropoutProbability = P;
    spec.rngDump = true;
    spec.seedStorage = storage;
    spec.seedValue = known.seed;
    spec.offsetValue = known.offset;
    return spec;
}

// The rng_dump the plan writes for `spec`, [1, heads, 4, 4], seeded as the spec says.
std::vector<float> runDump(const SdpaGraphSpec& spec, const PhiloxKnownMask& known)
{
    const auto graph = makeSdpaGraph(spec);
    const std::vector<int64_t> qDims = {1, spec.heads, 4, 8};
    const std::vector<int64_t> kvDims = {1, spec.kvHeads, 4, 8};
    Tensor<float> q(qDims);
    Tensor<float> k(kvDims);
    Tensor<float> v(kvDims);
    Tensor<float> o(qDims);
    Tensor<float> dump({1, spec.heads, 4, 4});
    Tensor<int64_t> seed({1});
    Tensor<int64_t> offset({1});
    q.fillWithRandomValues(-1.0F, 1.0F, 91);
    k.fillWithRandomValues(-1.0F, 1.0F, 92);
    v.fillWithRandomValues(-1.0F, 1.0F, 93);
    dump.fillWithValue(7.0F);
    seed.fillWithValue(known.seed);
    offset.fillWithValue(known.offset);

    std::unordered_map<int64_t, void*> variantPack = {{uid::Q, q.memory().hostData()},
                                                      {uid::K, k.memory().hostData()},
                                                      {uid::V, v.memory().hostData()},
                                                      {uid::O, o.memory().hostData()},
                                                      {uid::RNG_DUMP, dump.memory().hostData()}};
    if(spec.seedStorage != OperandStorage::BAKED)
    {
        variantPack[uid::SEED] = seed.memory().hostData();
        variantPack[uid::OFFSET] = offset.memory().hostData();
    }
    CpuReferenceGraphExecutor executor;
    EXPECT_TRUE(executor.isApplicable(graph.GetBufferPointer(), graph.GetSize()));
    executor.execute(graph.GetBufferPointer(), graph.GetSize(), variantPack);
    return {dump.memory().hostData(), dump.memory().hostData() + dump.elementCount()};
}

void expectKnownMask(const std::vector<float>& dump, const PhiloxKnownMask& known, int64_t heads)
{
    ASSERT_EQ(dump.size(), static_cast<size_t>(heads * 16));
    for(int64_t h = 0; h < heads; ++h)
    {
        for(int64_t i = 0; i < 4; ++i)
        {
            for(int64_t j = 0; j < 4; ++j)
            {
                EXPECT_EQ(dump[static_cast<size_t>(h * 16 + i * 4 + j)],
                          philoxKnownMaskKeeps(known, h, i, j) ? 1.0F : 0.0F)
                    << "(" << h << ", " << i << ", " << j << ")";
            }
        }
    }
}

struct WideOperandCase
{
    PhiloxKnownMask known;
    OperandStorage storage;
    const char* storageName;
};

} // namespace

class TestSdpaFwdPlanPhiloxOperands : public ::testing::TestWithParam<WideOperandCase>
{
};

TEST_P(TestSdpaFwdPlanPhiloxOperands, DumpEqualsTheIndependentMask)
{
    const auto& param = GetParam();
    expectKnownMask(runDump(philoxSpec(param.known, param.storage), param.known), param.known, 2);
}

INSTANTIATE_TEST_SUITE_P(,
                         TestSdpaFwdPlanPhiloxOperands,
                         ::testing::ValuesIn([] {
                             std::vector<WideOperandCase> cases;
                             for(const auto& known : PHILOX_KNOWN_MASKS)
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
TEST(TestSdpaFwdPlanPhiloxHeads, MaskHeadsComeFromTheQueryNotFromKAndV)
{
    for(const auto& known : PHILOX_KNOWN_MASKS)
    {
        auto spec = philoxSpec(known, OperandStorage::TENSOR);
        spec.heads = 4;
        spec.kvHeads = 2;
        SCOPED_TRACE(known.name);
        expectKnownMask(runDump(spec, known), known, 4);
    }
}

// Probability 0 drops nothing: the dump is all ones whatever the seed holds.
TEST(TestSdpaFwdPlanPhiloxHeads, ZeroProbabilityWritesAnAllOnesDump)
{
    const auto& known = PHILOX_KNOWN_MASKS[1];
    auto spec = philoxSpec(known, OperandStorage::TENSOR);
    spec.dropoutProbability = 0.0F;
    const auto dump = runDump(spec, known);
    ASSERT_EQ(dump.size(), 32U);
    for(const auto value : dump)
    {
        EXPECT_EQ(value, 1.0F);
    }
}

// Philox dropout has no paged form, with or without a dump: the same graph is served with a dense
// K and declined with a paged one (including when rng_dump's last dim matches the page block size).
TEST(TestSdpaFwdPlanPhiloxHeads, PagedKIsDeclinedWithAndWithoutADump)
{
    CpuReferenceGraphExecutor executor;
    for(const bool withDump : {false, true})
    {
        SCOPED_TRACE(withDump ? "with rng_dump" : "without rng_dump");
        auto spec = philoxSpec(PHILOX_KNOWN_MASKS[0], OperandStorage::TENSOR);
        spec.rngDump = withDump;
        const auto dense = makeSdpaGraph(spec);
        EXPECT_TRUE(executor.isApplicable(dense.GetBufferPointer(), dense.GetSize()));
        spec.pagedK = true;
        const auto paged = makeSdpaGraph(spec);
        EXPECT_FALSE(executor.isApplicable(paged.GetBufferPointer(), paged.GetSize()));

        if(withDump)
        {
            const auto graph = UnPackGraph(paged.GetBufferPointer());
            for(auto& tensor : graph->tensors)
            {
                if(tensor->uid == static_cast<int64_t>(uid::RNG_DUMP))
                {
                    tensor->dims = {1, spec.heads, 4, 4};
                    tensor->strides = {spec.heads * 16, 16, 4, 1};
                }
            }
            flatbuffers::FlatBufferBuilder builder;
            builder.Finish(Graph::Pack(builder, graph.get()));
            EXPECT_FALSE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
        }
    }
}

TEST(TestSdpaFwdPlanPhiloxHeads, Int32SeedAndOffsetSignExtendAcrossAllStorages)
{
    constexpr int32_t SEED32 = -3;
    constexpr int32_t OFFSET32 = -7;
    const hipdnn_test_sdk::utilities::PhiloxMaskShape shape{1, 2, 4, 4};
    std::vector<float> expected(32);
    hipdnn_test_sdk::utilities::fillPhiloxKeepMask(
        expected.data(),
        static_cast<uint64_t>(static_cast<int64_t>(SEED32)),
        static_cast<uint64_t>(static_cast<int64_t>(OFFSET32)),
        P,
        shape);

    for(const auto storage :
        {OperandStorage::TENSOR, OperandStorage::BAKED, OperandStorage::RUNTIME_PASS_BY_VALUE})
    {
        const auto spec = philoxSpec(PHILOX_KNOWN_MASKS[0], storage);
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

        const std::vector<int64_t> qDims = {1, 2, 4, 8};
        Tensor<float> q(qDims);
        Tensor<float> k(qDims);
        Tensor<float> v(qDims);
        Tensor<float> o(qDims);
        Tensor<float> dump({1, 2, 4, 4});
        Tensor<int32_t> seed({1});
        Tensor<int32_t> offset({1});
        q.fillWithRandomValues(-1.0F, 1.0F, 91);
        k.fillWithRandomValues(-1.0F, 1.0F, 92);
        v.fillWithRandomValues(-1.0F, 1.0F, 93);
        dump.fillWithValue(7.0F);
        seed.fillWithValue(SEED32);
        offset.fillWithValue(OFFSET32);

        std::unordered_map<int64_t, void*> variantPack
            = {{uid::Q, q.memory().hostData()},
               {uid::K, k.memory().hostData()},
               {uid::V, v.memory().hostData()},
               {uid::O, o.memory().hostData()},
               {uid::RNG_DUMP, dump.memory().hostData()}};
        if(storage != OperandStorage::BAKED)
        {
            variantPack[uid::SEED] = seed.memory().hostData();
            variantPack[uid::OFFSET] = offset.memory().hostData();
        }
        CpuReferenceGraphExecutor executor;
        ASSERT_TRUE(executor.isApplicable(builder.GetBufferPointer(), builder.GetSize()));
        executor.execute(builder.GetBufferPointer(), builder.GetSize(), variantPack);
        const std::vector<float> actual(dump.memory().hostData(),
                                        dump.memory().hostData() + dump.elementCount());
        EXPECT_EQ(actual, expected);
    }
}
