// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/KernelDefinition.hpp>

#include "engines/kernel_ingestor_engine/packs/Gfx942ConvWgradNumericsRefusal.hpp"

/**
 * @file TestGfx942ConvWgradNumericsRefusal.cpp
 * @brief The gfx942 wgrad pack's numerics refusal table (Gfx942ConvWgradNumericsRefusal.hpp):
 *        the problem key, which candidates a listed problem drops, that a refusal drops
 *        the last candidate too (another engine serves the problem), and the shipped
 *        table's format. Host-only.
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

/// The first problem the shipped table lists, parsed back from its key, and its ids.
std::pair<wgrad::Problem, std::vector<std::string>> firstListedProblem()
{
    std::string key;
    for(const auto& [k, ids] : refusal::refused())
    {
        if(key.empty() || k < key)
        {
            key = k;
        }
    }
    EXPECT_FALSE(key.empty()) << "the shipped table lists no problem";
    std::vector<std::string> fields;
    std::stringstream stream(key);
    for(std::string field; std::getline(stream, field, ',');)
    {
        fields.push_back(field);
    }
    wgrad::Problem p{};
    if(fields.size() != 16)
    {
        ADD_FAILURE() << key;
        return {p, {}};
    }
    p.n = std::stoll(fields[0]);
    p.c = std::stoll(fields[1]);
    p.k = std::stoll(fields[2]);
    p.hi = std::stoll(fields[3]);
    p.wi = std::stoll(fields[4]);
    p.y = std::stoll(fields[5]);
    p.x = std::stoll(fields[6]);
    p.strideH = std::stoll(fields[7]);
    p.strideW = std::stoll(fields[8]);
    p.padH = std::stoll(fields[9]);
    p.padW = std::stoll(fields[10]);
    p.dilationH = std::stoll(fields[11]);
    p.dilationW = std::stoll(fields[12]);
    p.groups = std::stoll(fields[13]);
    p.dtype = fields[14] == "bf16" ? wgrad::ElementType::BF16 : wgrad::ElementType::FP16;
    p.dwFloat = fields[15] == "f32";
    EXPECT_EQ(refusal::problemKey(p), key);
    const auto& listed = refusal::refused().at(key);
    std::vector<std::string> ids(listed.begin(), listed.end());
    std::sort(ids.begin(), ids.end());
    return {p, ids};
}

KernelDefinition kernelWithId(const std::string& id)
{
    KernelDefinition kernel;
    kernel.kernelId = hipdnn_flatbuffers_sdk::utilities::parseUuid(id);
    return kernel;
}

TEST(TestGfx942ConvWgradNumericsRefusal, AListedProblemDropsItsKernelsAmongTheKeptCandidates)
{
    const auto [problem, ids] = firstListedProblem();
    ASSERT_FALSE(ids.empty());
    // A listed kernel, an unlisted one, and a listed one already dropped.
    auto all = kernels(1);
    all.insert(all.begin(), kernelWithId(ids.front()));
    all.push_back(kernelWithId(ids.back()));
    const auto candidates = pointers(all);
    std::vector<bool> keep{true, true, false};
    refusal::apply(problem, candidates, keep);
    EXPECT_EQ(keep, (std::vector<bool>{false, true, false}));
}

TEST(TestGfx942ConvWgradNumericsRefusal, ARefusalDropsTheLastCandidateToo)
{
    const auto [problem, ids] = firstListedProblem();
    ASSERT_FALSE(ids.empty());
    // Every candidate listed: none is kept, and another engine serves the problem.
    std::vector<KernelDefinition> all;
    for(const auto& id : ids)
    {
        all.push_back(kernelWithId(id));
    }
    const auto candidates = pointers(all);
    std::vector<bool> keep(all.size(), true);
    refusal::apply(problem, candidates, keep);
    EXPECT_EQ(keep, std::vector<bool>(all.size(), false));
    // A problem the table does not list keeps every candidate.
    std::vector<bool> every(all.size(), true);
    refusal::apply(wgrad::Problem{1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1}, candidates, every);
    EXPECT_EQ(every, std::vector<bool>(all.size(), true));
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
