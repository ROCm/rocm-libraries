// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/kernel_ingestor_engine/packs/ConvColdRefusal.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvWgradNumericsRefusal.hpp"

/**
 * @file TestConvKernelRefusal.cpp
 * @brief The conv AOT packs' kernel-id refusal tables (ConvColdRefusal.hpp,
 *        ConvWgradNumericsRefusal.hpp): which candidates a table drops, that a cold
 *        refusal never takes away the last candidate while a numerics refusal does, and
 *        the shipped tables' keys. Host-only.
 */
namespace
{

namespace cold = hip_kernel_provider::kernel_ingestor_engine::conv_cold_refusal;
namespace numerics = hip_kernel_provider::kernel_ingestor_engine::conv_wgrad_numerics_refusal;
using hipdnn_plugin_sdk::ingestor::KernelDefinition;

std::vector<KernelDefinition> kernels(size_t count)
{
    std::vector<KernelDefinition> out(count);
    for(size_t i = 0; i < count; ++i)
    {
        out[i].kernelId[0] = static_cast<uint8_t>(i + 1);
    }
    return out;
}

std::vector<const KernelDefinition*> pointers(const std::vector<KernelDefinition>& all)
{
    std::vector<const KernelDefinition*> out;
    out.reserve(all.size());
    for(const auto& kernel : all)
    {
        out.push_back(&kernel);
    }
    return out;
}

std::string idOf(const KernelDefinition& kernel)
{
    return hipdnn_plugin_sdk::ingestor::toString(kernel.kernelId);
}

TEST(TestConvKernelRefusal, ATableDropsItsKernelsAmongTheKeptCandidates)
{
    const auto all = kernels(4);
    const auto candidates = pointers(all);
    std::vector<bool> keep{true, true, false, true};
    cold::dropRefused({idOf(all[0]), idOf(all[2])}, candidates, keep);
    EXPECT_EQ(keep, (std::vector<bool>{false, true, false, true}));
}

TEST(TestConvKernelRefusal, AColdRefusalNeverTakesAwayTheLastCandidate)
{
    const auto all = kernels(3);
    const auto candidates = pointers(all);
    std::vector<bool> keep{true, false, true};
    cold::dropRefused({idOf(all[0]), idOf(all[2])}, candidates, keep);
    EXPECT_EQ(keep, (std::vector<bool>{true, false, true}));
    // An empty table, or a problem out of scope, keeps every candidate.
    std::vector<bool> every(3, true);
    cold::dropRefused({}, candidates, every);
    EXPECT_EQ(every, std::vector<bool>(3, true));
    cold::apply(false, candidates, every);
    EXPECT_EQ(every, std::vector<bool>(3, true));
    numerics::apply(
        numerics::problemKey(1, 2, 3, 4, 5, 1, 1, 1, 1, 0, 0, 1, 1, 1, "bf16"), candidates, every);
    EXPECT_EQ(every, std::vector<bool>(3, true));
}

TEST(TestConvKernelRefusal, ANumericsRefusalCanLeaveNoCandidate)
{
    // The numerics table is a correctness refusal: a refused kernel is dropped even when
    // it is the last candidate, so the problem goes to another engine.
    const auto all = kernels(3);
    const auto candidates = pointers(all);
    std::vector<bool> keep{true, false, true};
    EXPECT_FALSE(cold::clearRefused({idOf(all[0]), idOf(all[2])}, candidates, keep));
    EXPECT_EQ(keep, (std::vector<bool>{false, false, false}));
    std::vector<bool> some{true, true, true};
    EXPECT_TRUE(cold::clearRefused({idOf(all[1])}, candidates, some));
    EXPECT_EQ(some, (std::vector<bool>{true, false, true}));
}

TEST(TestConvKernelRefusal, AnAnyPaddingRowRefusesItsKernelAtEveryPadding)
{
    EXPECT_EQ(numerics::anyPaddingKey("2,64,128,56,28,3,3,1,1,1,2,1,1,1,bf16"),
              "2,64,128,56,28,3,3,1,1,*,*,1,1,1,bf16");
    // The first any-padding row of the shipped table, on paddings its sweeps ran and did not.
    std::string shape;
    std::string id;
    for(const auto& [key, ids] : numerics::refused())
    {
        if(key.find('*') != std::string::npos && (shape.empty() || key < shape))
        {
            shape = key;
            id = *ids.begin();
        }
    }
    ASSERT_FALSE(shape.empty()) << "the table holds no any-padding row";
    std::vector<KernelDefinition> all(2);
    all[1].kernelId = hipdnn_flatbuffers_sdk::utilities::parseUuid(id);
    for(const auto* padding : {"0,0", "1,1", "2,2", "0,1"})
    {
        auto key = shape;
        key.replace(key.find("*,*"), 3, padding);
        std::vector<bool> keep(2, true);
        numerics::apply(key, pointers(all), keep);
        EXPECT_EQ(keep, (std::vector<bool>{true, false})) << key;
        // Another stride is another problem.
        key.replace(key.find(",3,3,1,1,"), 9, ",3,3,2,2,");
        keep.assign(2, true);
        numerics::apply(key, pointers(all), keep);
        EXPECT_EQ(keep, (std::vector<bool>{true, true})) << key;
    }
}

TEST(TestConvKernelRefusal, TheShippedTablesAreWellFormed)
{
    for(const auto& id : cold::refusedIds())
    {
        EXPECT_EQ(id.size(), 36U) << id;
    }
    EXPECT_EQ(numerics::problemKey(2, 64, 128, 56, 28, 3, 3, 1, 1, 1, 1, 1, 1, 1, "fp16"),
              "2,64,128,56,28,3,3,1,1,1,1,1,1,1,fp16");
    for(const auto& [shape, ids] : numerics::refused())
    {
        EXPECT_EQ(std::count(shape.begin(), shape.end(), ','), 14) << shape;
        const auto dtype = shape.substr(shape.rfind(',') + 1);
        EXPECT_TRUE(dtype == "fp16" || dtype == "bf16") << shape;
        EXPECT_FALSE(ids.empty()) << shape;
        for(const auto& id : ids)
        {
            EXPECT_EQ(id.size(), 36U) << shape;
        }
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
