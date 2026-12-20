// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/kernel_ingestor_engine/packs/Gfx942ConvWgradNumericsRefusal.hpp"

/**
 * @file TestGfx942ConvWgradNumericsRefusal.cpp
 * @brief The gfx942 wgrad pack's numerics refusal table (Gfx942ConvWgradNumericsRefusal.hpp):
 *        the problem key, which candidates a table drops, that a refusal never takes away
 *        the last candidate, and the shipped table's format. Host-only.
 */
namespace
{

namespace refusal = hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad_numerics_refusal;
namespace wgrad = hip_kernel_provider::kernel_ingestor_engine::gfx942_conv_wgrad;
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

TEST(TestGfx942ConvWgradNumericsRefusal, TheProblemKeyStatesTheWholeProblem)
{
    const wgrad::Problem p{
        8, 128, 256, 96, 64, 3, 3, 2, 1, 1, 0, 1, 2, 4, wgrad::ElementType::BF16, false};
    EXPECT_EQ(refusal::problemKey(p), "8,128,256,96,64,3,3,2,1,1,0,1,2,4,bf16,a");
    auto f = p;
    f.dtype = wgrad::ElementType::FP16;
    f.dwFloat = true;
    EXPECT_EQ(refusal::problemKey(f), "8,128,256,96,64,3,3,2,1,1,0,1,2,4,fp16,f32");
}

TEST(TestGfx942ConvWgradNumericsRefusal, ATableDropsItsKernelsAmongTheKeptCandidates)
{
    const auto all = kernels(4);
    const auto candidates = pointers(all);
    std::vector<bool> keep{true, true, false, true};
    refusal::dropRefused({idOf(all[0]), idOf(all[2])}, candidates, keep);
    EXPECT_EQ(keep, (std::vector<bool>{false, true, false, true}));
}

TEST(TestGfx942ConvWgradNumericsRefusal, ARefusalNeverTakesAwayTheLastCandidate)
{
    const auto all = kernels(3);
    const auto candidates = pointers(all);
    std::vector<bool> keep{true, false, true};
    refusal::dropRefused({idOf(all[0]), idOf(all[2])}, candidates, keep);
    EXPECT_EQ(keep, (std::vector<bool>{true, false, true}));
    // An empty set, or a problem the table does not list, keeps every candidate.
    std::vector<bool> every(3, true);
    refusal::dropRefused({}, candidates, every);
    EXPECT_EQ(every, std::vector<bool>(3, true));
    refusal::apply(wgrad::Problem{1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1}, candidates, every);
    EXPECT_EQ(every, std::vector<bool>(3, true));
}

TEST(TestGfx942ConvWgradNumericsRefusal, TheShippedTableIsWellFormed)
{
    for(const auto& [key, ids] : refusal::refused())
    {
        EXPECT_EQ(std::count(key.begin(), key.end(), ','), 15) << key;
        EXPECT_FALSE(ids.empty()) << key;
        for(const auto& id : ids)
        {
            EXPECT_EQ(id.size(), 36U) << key;
        }
    }
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
