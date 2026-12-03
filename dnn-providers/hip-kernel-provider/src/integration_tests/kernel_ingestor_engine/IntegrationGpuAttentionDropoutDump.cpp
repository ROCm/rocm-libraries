// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HIPDNN_ENABLE_SDPA)

#include <algorithm>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <hipdnn_frontend/Types.hpp>

#include "FlydslSdpaFrontendGraphs.hpp"
#include "IngestorIntegrationSupport.hpp"

/**
 * @file IntegrationGpuAttentionDropoutDump.cpp
 * @brief rocKE's dense and unified 2D attention engines with Philox dropout and an rng_dump,
 *        end to end through the frontend-built lane (FlydslSdpaFrontendGraphs.hpp): the dump op
 *        (hipkernel:AttentionDropoutDump) found in the shipped shard and launched after the
 *        attention kernel, every dump element 0 or 1 at a keep rate near 1 - p, and O against
 *        hipDNN's CPU reference, which drops by the dump (SEM-015). A dense graph with a dump is
 *        saved without its plan: a saved plan restores one launch.
 */
namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

namespace
{

struct DropoutDumpCase
{
    const char* name;
    FrontendSdpaSpec spec;
    /// The engine's name after its arch, e.g. "AttentionDense" for hipkernel:Gfx950AttentionDense.
    const char* engine;
    /// An arch whose catalog has no kernel for the case, or nullptr.
    const char* unservedArch = nullptr;
};

} // namespace

/// Each case pins a rocKE engine, which needs no FlyDSL objects; the test skips by rocKE's own
/// architectures.
template <>
struct LaneNeedsFlydsl<DropoutDumpCase> : std::false_type
{
};

namespace
{

using IntegrationGpuAttentionDropoutDump = IntegrationGpuFlydslFrontendLane<DropoutDumpCase>;

constexpr const char* DENSE = "AttentionDense";
constexpr const char* UNIFIED_2D = "AttentionUnified2D";

std::string caseName(const ::testing::TestParamInfo<DropoutDumpCase>& info)
{
    return info.param.name;
}

/// @p spec at 64 query heads over its 8 KV heads, a head pair the unified 2D kernels bake.
FrontendSdpaSpec unified2D(FrontendSdpaSpec spec)
{
    spec.queryHeads = 64;
    return spec;
}

/// The causal cases cover dump elements the attention kernel never reaches (the tiles the mask
/// skips). The shapes are in the shipped dropout catalogs: dense lengths a multiple of the
/// kernels' tiles, a unified 2D head pair its kernels bake. Per-batch lengths stay out: the
/// unified 2D engines decline seq_len tensors.
std::vector<DropoutDumpCase> dropoutDumpCases()
{
    std::vector<DropoutDumpCase> cases;

    FrontendSdpaSpec base;
    base.kvHeads = 8;
    base.headSize = 128;
    // The gfx950 engines write no LSE.
    base.withStats = false;
    base.dropout = FrontendDropout{};

    FrontendSdpaSpec noMask = base;
    noMask.name = "dropout_dump_no_mask";
    noMask.seqQ = 512;
    noMask.seqKv = 512;
    noMask.rightBound.reset();
    cases.push_back({"DenseNoMask", noMask, DENSE});
    // gfx942's unified 2D dropout kernels are all bottom-right causal.
    cases.push_back({"Unified2DNoMask", unified2D(noMask), UNIFIED_2D, "gfx942"});

    FrontendSdpaSpec causal = base;
    causal.name = "dropout_dump_causal";
    causal.dataType = hipdnn_frontend::DataType::HALF;
    causal.seqQ = 512;
    causal.seqKv = 512;
    cases.push_back({"DenseCausal", causal, DENSE});
    cases.push_back({"Unified2DCausal", unified2D(causal), UNIFIED_2D});
    return cases;
}

std::vector<DropoutDumpCase> denseCases()
{
    std::vector<DropoutDumpCase> cases;
    for(const auto& testCase : dropoutDumpCases())
    {
        if(std::string(testCase.engine) == DENSE)
        {
            cases.push_back(testCase);
        }
    }
    return cases;
}

FrontendSdpaSpec pinnedSpec(const DropoutDumpCase& testCase, const std::string& arch)
{
    auto spec = testCase.spec;
    spec.engine = "hipkernel:G" + arch.substr(1) + testCase.engine;
    spec.engineArch = arch;
    return spec;
}

} // namespace

TEST_P(IntegrationGpuAttentionDropoutDump, WritesTheDumpTheCpuReferenceDropsBy)
{
    if(_arch != "gfx942" && _arch != "gfx950")
    {
        GTEST_SKIP() << "rocKE's attention dropout ships for gfx942 and gfx950 only";
    }
    if(GetParam().unservedArch != nullptr && _arch == GetParam().unservedArch)
    {
        GTEST_SKIP() << "no " << _arch << " dropout kernel serves this case";
    }
    const auto spec = pinnedSpec(GetParam(), _arch);
    auto sdpa = buildFrontendSdpaGraph(spec);
    validateServeAndVerify(sdpa, spec.dataType);
}

INSTANTIATE_TEST_SUITE_P(Philox,
                         IntegrationGpuAttentionDropoutDump,
                         ::testing::ValuesIn(dropoutDumpCases()),
                         caseName);

using IntegrationGpuAttentionDropoutDumpSave = IntegrationGpuFlydslFrontendLane<DropoutDumpCase>;

TEST_P(IntegrationGpuAttentionDropoutDumpSave, SavesTheDenseGraphWithoutItsPlan)
{
    if(_arch != "gfx942" && _arch != "gfx950")
    {
        GTEST_SKIP() << "rocKE's attention dropout ships for gfx942 and gfx950 only";
    }
    const auto spec = pinnedSpec(GetParam(), _arch);
    auto sdpa = buildFrontendSdpaGraph(spec);
    ASSERT_NO_FATAL_FAILURE(validateServeAndVerify(sdpa, spec.dataType));
    int64_t engineId = 0;
    ASSERT_EQ(sdpa.graph->get_execution_plan_engine_id(engineId).code,
              hipdnn_frontend::ErrorCode::OK);
    std::vector<hipdnn_frontend::BehaviorNote> notes;
    ASSERT_EQ(sdpa.graph->get_behavior_notes_for_engine(engineId, notes).code,
              hipdnn_frontend::ErrorCode::OK);
    EXPECT_EQ(std::count(notes.begin(),
                         notes.end(),
                         hipdnn_frontend::BehaviorNote::SUPPORTS_EXECUTION_PLAN_SERIALIZATION),
              0);
    const auto graphSave = detail::saveInForm(*sdpa.graph, SaveForm::GRAPH_AND_PLAN);
    EXPECT_EQ(graphSave.second.code, hipdnn_frontend::ErrorCode::OK) << graphSave.second.err_msg;
    const auto planSave = detail::saveInForm(*sdpa.graph, SaveForm::PLAN_ONLY);
    EXPECT_NE(planSave.second.code, hipdnn_frontend::ErrorCode::OK)
        << "a plan that writes an rng_dump was saved (" << planSave.first.size() << " bytes)";
}

INSTANTIATE_TEST_SUITE_P(Philox,
                         IntegrationGpuAttentionDropoutDumpSave,
                         ::testing::ValuesIn(denseCases()),
                         caseName);

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HIPDNN_ENABLE_SDPA
