// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HKP_TEST_GFX950_BATCHNORM_BWD_AOT)

#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "IntegrationGpuBatchnormAot.hpp"

// ---- hipkernel:Gfx950BatchnormBwdAot: the shipped batchnorm backward catalog on the GPU ----
//
// The engine serves batchnorm backward for fp16, bf16 and fp32 activations in channel-first and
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

struct Gfx950BatchnormBwdTraits
{
    static constexpr const char* ENGINE_NAME = "hipkernel:Gfx950BatchnormBwdAot";
    static constexpr const char* ARCH = "gfx950";
    static constexpr const char* CACHE_TAG = "gfx950-batchnorm-bwd";

    static const std::vector<std::string>& families()
    {
        static const std::vector<std::string> s_families{"bwd", "mcw", "nhwc", "ro", "split"};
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
                add("BwdSaved", Form::BWD_SAVED, shape, io, io);
            }
        }
        // No saved statistics: the pre-pass recomputes them from X.
        for(const auto index : {0U, 1U, 3U, 4U, 5U, 8U, 11U})
        {
            for(const auto io : ioDtypes())
            {
                add("BwdNotSaved", Form::BWD_NOT_SAVED, coreShapes()[index], io, io);
            }
        }
        // f32 dY beside a 16-bit activation.
        for(const auto index : {1U, 4U, 8U})
        {
            for(const auto io : {DataType::HALF, DataType::BFLOAT16})
            {
                add("BwdMixed", Form::BWD_SAVED, coreShapes()[index], io, DataType::FLOAT);
                add("BwdNotSavedMixed",
                    Form::BWD_NOT_SAVED,
                    coreShapes()[index],
                    io,
                    DataType::FLOAT);
            }
        }
        // Shapes the catalog's families are built for: many channels per wave, the read-once
        // kernels, odd-channel channels-last and a 16-bit stream beside a long row.
        const Shape mcw{{2, 512, 8, 4}, false};
        const Shape ro{{128, 128, 16, 16}, false};
        const Shape roFp32{{2, 128, 100, 100}, false};
        const Shape mcwFp32{{16, 512, 20, 20}, false};
        const Shape oddNhwc{{16, 5, 28, 28}, true};
        const Shape longRow{{16, 80, 1, 200}, false};
        add("BwdFamilySaved",
            Form::BWD_SAVED,
            mcw,
            DataType::HALF,
            DataType::HALF,
            {"mcw", "split", "bwd"});
        add("BwdFamilyNotSaved",
            Form::BWD_NOT_SAVED,
            mcw,
            DataType::HALF,
            DataType::HALF,
            {"mcw", "split", "bwd"});
        add("BwdFamilySaved",
            Form::BWD_SAVED,
            ro,
            DataType::HALF,
            DataType::HALF,
            {"ro", "mcw", "split", "bwd"});
        add("BwdFamilyNotSaved",
            Form::BWD_NOT_SAVED,
            ro,
            DataType::HALF,
            DataType::HALF,
            {"ro", "mcw", "split", "bwd"});
        add("BwdFamilySaved", Form::BWD_SAVED, roFp32, DataType::FLOAT, DataType::FLOAT, {"ro"});
        add("BwdFamilyNotSaved",
            Form::BWD_NOT_SAVED,
            roFp32,
            DataType::FLOAT,
            DataType::FLOAT,
            {"ro"});
        add("BwdFamilySaved",
            Form::BWD_SAVED,
            mcwFp32,
            DataType::FLOAT,
            DataType::FLOAT,
            {"mcw", "split"});
        add("BwdFamilyNotSaved",
            Form::BWD_NOT_SAVED,
            mcwFp32,
            DataType::FLOAT,
            DataType::FLOAT,
            {"mcw", "split"});
        add("BwdFamilySaved", Form::BWD_SAVED, oddNhwc, DataType::HALF, DataType::HALF, {"nhwc"});
        add("BwdFamilyNotSaved",
            Form::BWD_NOT_SAVED,
            oddNhwc,
            DataType::FLOAT,
            DataType::FLOAT,
            {"nhwc"});
        add("BwdFamilySaved",
            Form::BWD_SAVED,
            longRow,
            DataType::BFLOAT16,
            DataType::BFLOAT16,
            {"split"});
        add("BwdFamilyNotSaved",
            Form::BWD_NOT_SAVED,
            longRow,
            DataType::BFLOAT16,
            DataType::BFLOAT16,
            {"split"});
        // Read-once kernels planned for a device that holds few CTAs at once, with and without
        // saved statistics.
        for(const auto capacity : {64, 17})
        {
            add("BwdLowCapacity",
                Form::BWD_SAVED,
                ro,
                DataType::HALF,
                DataType::HALF,
                {},
                capacity);
            add("BwdLowCapacityNotSaved",
                Form::BWD_NOT_SAVED,
                ro,
                DataType::HALF,
                DataType::HALF,
                {},
                capacity);
            add("BwdLowCapacityNotSaved",
                Form::BWD_NOT_SAVED,
                roFp32,
                DataType::FLOAT,
                DataType::FLOAT,
                {},
                capacity);
        }
        return cases;
    }();
    return s_cases;
}

} // namespace

class IntegrationGpuGfx950BatchnormBwdAot : public BatchnormAotHarness<Gfx950BatchnormBwdTraits>
{
};

TEST_P(IntegrationGpuGfx950BatchnormBwdAot, DefaultPickAndEveryFamilyMatchCpuReference)
{
    defaultPickAndEveryFamilyMatchCpuReference(GetParam());
}

TEST_F(IntegrationGpuGfx950BatchnormBwdAot, EveryFamilyOfTheCatalogServesSomeCase)
{
    std::set<std::string> served;
    for(const auto& testCase : cases())
    {
        const auto families = familiesServing(testCase);
        served.insert(families.begin(), families.end());
    }
    EXPECT_EQ(served,
              std::set<std::string>(Gfx950BatchnormBwdTraits::families().begin(),
                                    Gfx950BatchnormBwdTraits::families().end()));
}

TEST_F(IntegrationGpuGfx950BatchnormBwdAot, TheDocumentedRefusalsAreNotOffered)
{
    const auto expectRefused = [this](const BnCase& testCase) {
        const auto built = buildBatchnormGraph(testCase);
        EXPECT_FALSE(offered(built)) << testCase.name << " must not be offered";
    };
    const std::vector<int64_t> dims{2, 16, 8, 8};
    // The other operations' graphs belong to their own engines.
    expectRefused(
        makeCase("Other", Form::INFER_INV_VARIANCE, dims, false, DataType::HALF, DataType::HALF));
    expectRefused(
        makeCase("Other", Form::TRAIN_PLAIN, dims, false, DataType::HALF, DataType::HALF));
    // A Y of another 16-bit dtype than X, and a 16-bit Y beside an f32 X.
    expectRefused(
        makeCase("Mixed", Form::BWD_SAVED, dims, false, DataType::HALF, DataType::BFLOAT16));
    expectRefused(makeCase("Mixed", Form::BWD_SAVED, dims, false, DataType::FLOAT, DataType::HALF));
    // Activations padded past their packed strides.
    auto padded = makeCase("Padded", Form::BWD_SAVED, dims, false, DataType::HALF, DataType::HALF);
    padded.activationStridesOverride = {1032, 64, 8, 1};
    expectRefused(padded);
    // 2^31 elements: past the 32-bit index of the kernels.
    expectRefused(makeCase(
        "Huge", Form::BWD_SAVED, {2048, 2048, 8, 64}, false, DataType::HALF, DataType::HALF));
    expectRefused(makeCase(
        "Huge", Form::BWD_SAVED, {2048, 2048, 8, 64}, true, DataType::HALF, DataType::HALF));
}

TEST_F(IntegrationGpuGfx950BatchnormBwdAot, RuntimeScalarsAndLaunchGuards)
{
    runtimeScalarsAndLaunchGuards(
        makeCase(
            "Guard", Form::BWD_NOT_SAVED, {4, 64, 14, 14}, false, DataType::HALF, DataType::HALF),
        "split");
}

INSTANTIATE_TEST_SUITE_P(AotCatalog,
                         IntegrationGpuGfx950BatchnormBwdAot,
                         ::testing::ValuesIn(cases()),
                         [](const auto& info) { return info.param.name; });

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HKP_TEST_GFX950_BATCHNORM_BWD_AOT
