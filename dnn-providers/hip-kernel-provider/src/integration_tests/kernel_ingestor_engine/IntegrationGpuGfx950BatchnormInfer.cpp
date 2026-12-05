// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HKP_TEST_GFX950_BATCHNORM_INFER_AOT)

#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "IntegrationGpuBatchnormAot.hpp"

// ---- hipkernel:Gfx950BatchnormInferAot: the shipped batchnorm inference catalog on the GPU ----
//
// The engine serves batchnorm inference for fp16, bf16 and fp32 activations in channel-first and
// channels-last layouts of rank 3, 4 and 5, with an f32 output beside a 16-bit one. Every case
// is built through the frontend, pinned to this engine, run once with the engine's own pick and
// once per kernel family the catalog ships (a family that cannot serve the problem is not
// offered a plan; the families a case must serve are listed with it), and each run is compared
// with the CPU reference executor. The suites are IntegrationGpuBatchnormAot.hpp's.

namespace hip_kernel_provider::kernel_ingestor_engine::integration
{

using namespace batchnorm_aot_test;

namespace
{

struct Gfx950BatchnormInferTraits
{
    static constexpr const char* ENGINE_NAME = "hipkernel:Gfx950BatchnormInferAot";
    static constexpr const char* ARCH = "gfx950";
    static constexpr const char* CACHE_TAG = "gfx950-batchnorm-infer";

    static const std::vector<std::string>& families()
    {
        static const std::vector<std::string> s_families{"dyn", "flat", "nhwc"};
        return s_families;
    }
};

const std::vector<BnCase>& cases()
{
    static const std::vector<BnCase> s_cases = [] {
        std::vector<BnCase> cases;
        const auto add = [&](const char* stem,
                             Form form,
                             const Shape& shape,
                             DataType io,
                             DataType out,
                             std::vector<std::string> mustServe = {},
                             int64_t residentCtas = 0) {
            cases.push_back(makeCase(stem,
                                     form,
                                     shape.dims,
                                     shape.channelsLast,
                                     io,
                                     out,
                                     std::move(mustServe),
                                     residentCtas,
                                     shapeLooseness(shape)));
        };
        for(const auto& shape : coreShapes())
        {
            for(const auto io : ioDtypes())
            {
                add("Inf", Form::INFER_INV_VARIANCE, shape, io, io);
            }
        }
        for(const auto index : {0U, 3U, 5U, 6U, 9U})
        {
            for(const auto io : ioDtypes())
            {
                add("InfEps", Form::INFER_VARIANCE_EPSILON, coreShapes()[index], io, io);
            }
        }
        // f32 output beside a 16-bit activation, both node types.
        for(const auto index : {1U, 4U, 8U})
        {
            for(const auto io : {DataType::HALF, DataType::BFLOAT16})
            {
                add("InfMixed", Form::INFER_INV_VARIANCE, coreShapes()[index], io, DataType::FLOAT);
                add("InfEpsMixed",
                    Form::INFER_VARIANCE_EPSILON,
                    coreShapes()[index],
                    io,
                    DataType::FLOAT);
            }
        }
        // Shapes the catalog's families are built for.
        const Shape nhwc{{1, 256, 12, 12}, true};
        add("InfFamilyIvar",
            Form::INFER_INV_VARIANCE,
            nhwc,
            DataType::HALF,
            DataType::HALF,
            {"nhwc"});
        add("InfFamilyEps",
            Form::INFER_VARIANCE_EPSILON,
            nhwc,
            DataType::FLOAT,
            DataType::FLOAT,
            {"nhwc"});
        const Shape flat{{64, 64, 32, 32}, false};
        add("InfFamilyIvar",
            Form::INFER_INV_VARIANCE,
            flat,
            DataType::HALF,
            DataType::HALF,
            {"dyn", "flat"});
        add("InfFamilyEps",
            Form::INFER_VARIANCE_EPSILON,
            flat,
            DataType::HALF,
            DataType::HALF,
            {"dyn", "flat"});
        return cases;
    }();
    return s_cases;
}

} // namespace

class IntegrationGpuGfx950BatchnormInferAot : public BatchnormAotHarness<Gfx950BatchnormInferTraits>
{
};

TEST_P(IntegrationGpuGfx950BatchnormInferAot, DefaultPickAndEveryFamilyMatchCpuReference)
{
    defaultPickAndEveryFamilyMatchCpuReference(GetParam());
}

TEST_F(IntegrationGpuGfx950BatchnormInferAot, EveryFamilyOfTheCatalogServesSomeCase)
{
    std::set<std::string> served;
    for(const auto& testCase : cases())
    {
        const auto families = familiesServing(testCase);
        served.insert(families.begin(), families.end());
    }
    EXPECT_EQ(served,
              std::set<std::string>(Gfx950BatchnormInferTraits::families().begin(),
                                    Gfx950BatchnormInferTraits::families().end()));
}

TEST_F(IntegrationGpuGfx950BatchnormInferAot, TheDocumentedRefusalsAreNotOffered)
{
    const auto expectRefused = [this](const BnCase& testCase) {
        auto built = buildBatchnormGraph(testCase);
        EXPECT_FALSE(offered(built)) << testCase.name << " must not be offered";
    };
    const std::vector<int64_t> dims{2, 16, 8, 8};
    // The other operations' graphs belong to their own engines.
    expectRefused(
        makeCase("Other", Form::TRAIN_PLAIN, dims, false, DataType::HALF, DataType::HALF));
    expectRefused(
        makeCase("Other", Form::BWD_NOT_SAVED, dims, false, DataType::HALF, DataType::HALF));
    // A Y of another 16-bit dtype than X, and a 16-bit Y beside an f32 X.
    expectRefused(makeCase(
        "Mixed", Form::INFER_INV_VARIANCE, dims, false, DataType::HALF, DataType::BFLOAT16));
    expectRefused(
        makeCase("Mixed", Form::INFER_INV_VARIANCE, dims, false, DataType::FLOAT, DataType::HALF));
    // Activations padded past their packed strides.
    auto padded
        = makeCase("Padded", Form::INFER_INV_VARIANCE, dims, false, DataType::HALF, DataType::HALF);
    padded.activationStridesOverride = {1032, 64, 8, 1};
    expectRefused(padded);
    // 2^31 elements: past the 32-bit index of the kernels.
    expectRefused(makeCase("Huge",
                           Form::INFER_INV_VARIANCE,
                           {2048, 2048, 8, 64},
                           false,
                           DataType::HALF,
                           DataType::HALF));
    expectRefused(makeCase("Huge",
                           Form::INFER_INV_VARIANCE,
                           {2048, 2048, 8, 64},
                           true,
                           DataType::HALF,
                           DataType::HALF));
}

TEST_F(IntegrationGpuGfx950BatchnormInferAot, LaunchGuardsRefuseBadBuffersAndScalars)
{
    launchGuardsRefuseBadBuffersAndScalars(makeCase("Guard",
                                                    Form::INFER_VARIANCE_EPSILON,
                                                    {32, 64, 28, 28},
                                                    false,
                                                    DataType::HALF,
                                                    DataType::HALF));
}

INSTANTIATE_TEST_SUITE_P(AotCatalog,
                         IntegrationGpuGfx950BatchnormInferAot,
                         ::testing::ValuesIn(cases()),
                         [](const auto& info) { return info.param.name; });

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HKP_TEST_GFX950_BATCHNORM_INFER_AOT
