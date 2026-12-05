// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#if defined(HIPDNN_ENABLE_KERNEL_INGESTOR) && defined(HKP_TEST_GFX950_BATCHNORM_FWD_TRAIN_AOT)

#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "IntegrationGpuBatchnormAot.hpp"

// ---- hipkernel:Gfx950BatchnormFwdTrainAot: the shipped batchnorm forward training catalog on the GPU ----
//
// The engine serves batchnorm forward training for fp16, bf16 and fp32 activations in channel-first and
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

struct Gfx950BatchnormFwdTrainTraits
{
    static constexpr const char* ENGINE_NAME = "hipkernel:Gfx950BatchnormFwdTrainAot";
    static constexpr const char* ARCH = "gfx950";
    static constexpr const char* CACHE_TAG = "gfx950-batchnorm-fwd-train";

    static const std::vector<std::string>& families()
    {
        static const std::vector<std::string> s_families{"dyn", "mcw", "nhwc", "ro", "split"};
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
                add("TrainRunSaved", Form::TRAIN_RUNNING_SAVED, shape, io, io);
            }
        }
        // Running statistics and the saved pair in the other combinations.
        for(const auto index : {0U, 4U, 5U, 8U})
        {
            for(const auto io : {DataType::HALF, DataType::FLOAT})
            {
                add("TrainRun", Form::TRAIN_RUNNING, coreShapes()[index], io, io);
                add("TrainSaved", Form::TRAIN_SAVED, coreShapes()[index], io, io);
                add("TrainPlain", Form::TRAIN_PLAIN, coreShapes()[index], io, io);
            }
        }
        // f32 output beside a 16-bit activation.
        for(const auto index : {1U, 4U, 8U})
        {
            for(const auto io : {DataType::HALF, DataType::BFLOAT16})
            {
                add("TrainMixed",
                    Form::TRAIN_RUNNING_SAVED,
                    coreShapes()[index],
                    io,
                    DataType::FLOAT);
            }
        }
        // Shapes the catalog's families are built for: many channels per wave, the read-once
        // kernels, odd-channel channels-last and a 16-bit stream beside a long row.
        const Shape mcw{{16, 256, 1, 1}, false};
        const Shape ro{{128, 128, 16, 16}, false};
        const Shape roFp32{{2, 128, 100, 100}, false};
        const Shape mcwFp32{{16, 512, 20, 20}, false};
        const Shape oddNhwc{{16, 5, 28, 28}, true};
        const Shape longRow{{16, 80, 1, 200}, false};
        add("TrainFamilyRunSaved",
            Form::TRAIN_RUNNING_SAVED,
            mcw,
            DataType::HALF,
            DataType::HALF,
            {"mcw", "split", "dyn"});
        add("TrainFamilyPlain",
            Form::TRAIN_PLAIN,
            mcw,
            DataType::HALF,
            DataType::HALF,
            {"mcw", "split", "dyn"});
        add("TrainFamilyRunSaved",
            Form::TRAIN_RUNNING_SAVED,
            ro,
            DataType::HALF,
            DataType::HALF,
            {"ro", "mcw", "split", "dyn"});
        add("TrainFamilyPlain",
            Form::TRAIN_PLAIN,
            ro,
            DataType::HALF,
            DataType::HALF,
            {"ro", "mcw", "split", "dyn"});
        add("TrainFamilyRunSaved",
            Form::TRAIN_RUNNING_SAVED,
            roFp32,
            DataType::FLOAT,
            DataType::FLOAT,
            {"ro"});
        add("TrainFamilyPlain",
            Form::TRAIN_PLAIN,
            roFp32,
            DataType::FLOAT,
            DataType::FLOAT,
            {"ro"});
        add("TrainFamilyRunSaved",
            Form::TRAIN_RUNNING_SAVED,
            mcwFp32,
            DataType::FLOAT,
            DataType::FLOAT,
            {"mcw", "split"});
        add("TrainFamilyPlain",
            Form::TRAIN_PLAIN,
            mcwFp32,
            DataType::FLOAT,
            DataType::FLOAT,
            {"mcw", "split"});
        add("TrainFamilyRunSaved",
            Form::TRAIN_RUNNING_SAVED,
            oddNhwc,
            DataType::HALF,
            DataType::HALF,
            {"nhwc"});
        add("TrainFamilyPlain",
            Form::TRAIN_PLAIN,
            oddNhwc,
            DataType::FLOAT,
            DataType::FLOAT,
            {"nhwc"});
        add("TrainFamilyRunSaved",
            Form::TRAIN_RUNNING_SAVED,
            longRow,
            DataType::BFLOAT16,
            DataType::BFLOAT16,
            {"split"});
        add("TrainFamilyPlain",
            Form::TRAIN_PLAIN,
            longRow,
            DataType::BFLOAT16,
            DataType::BFLOAT16,
            {"split"});
        // A row length that is not a multiple of the vector width.
        const Shape tail{{1, 16, 65, 65}, false};
        add("TrainTailRunSaved",
            Form::TRAIN_RUNNING_SAVED,
            tail,
            DataType::FLOAT,
            DataType::FLOAT,
            {"dyn"});
        add("TrainTailPlain", Form::TRAIN_PLAIN, tail, DataType::HALF, DataType::HALF, {"dyn"});
        // Read-once kernels planned for a device that holds few CTAs at once.
        for(const auto capacity : {64, 17})
        {
            add("TrainLowCapacity",
                Form::TRAIN_RUNNING_SAVED,
                ro,
                DataType::HALF,
                DataType::HALF,
                {},
                capacity);
            add("TrainLowCapacity",
                Form::TRAIN_PLAIN,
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

class IntegrationGpuGfx950BatchnormFwdTrainAot
    : public BatchnormAotHarness<Gfx950BatchnormFwdTrainTraits>
{
};

TEST_P(IntegrationGpuGfx950BatchnormFwdTrainAot, DefaultPickAndEveryFamilyMatchCpuReference)
{
    defaultPickAndEveryFamilyMatchCpuReference(GetParam());
}

TEST_F(IntegrationGpuGfx950BatchnormFwdTrainAot, EveryFamilyOfTheCatalogServesSomeCase)
{
    std::set<std::string> served;
    for(const auto& testCase : cases())
    {
        const auto families = familiesServing(testCase);
        served.insert(families.begin(), families.end());
    }
    EXPECT_EQ(served,
              std::set<std::string>(Gfx950BatchnormFwdTrainTraits::families().begin(),
                                    Gfx950BatchnormFwdTrainTraits::families().end()));
}

TEST_F(IntegrationGpuGfx950BatchnormFwdTrainAot, TheDocumentedRefusalsAreNotOffered)
{
    const auto expectRefused = [this](const BnCase& testCase) {
        auto built = buildBatchnormGraph(testCase);
        EXPECT_FALSE(offered(built)) << testCase.name << " must not be offered";
    };
    const std::vector<int64_t> dims{2, 16, 8, 8};
    // The other operations' graphs belong to their own engines.
    expectRefused(
        makeCase("Other", Form::INFER_INV_VARIANCE, dims, false, DataType::HALF, DataType::HALF));
    expectRefused(makeCase(
        "Other", Form::INFER_VARIANCE_EPSILON, dims, false, DataType::HALF, DataType::HALF));
    expectRefused(
        makeCase("Other", Form::BWD_NOT_SAVED, dims, false, DataType::HALF, DataType::HALF));
    // A Y of another 16-bit dtype than X, and a 16-bit Y beside an f32 X.
    expectRefused(makeCase(
        "Mixed", Form::TRAIN_RUNNING_SAVED, dims, false, DataType::HALF, DataType::BFLOAT16));
    expectRefused(
        makeCase("Mixed", Form::TRAIN_RUNNING_SAVED, dims, false, DataType::FLOAT, DataType::HALF));
    // Activations padded past their packed strides.
    auto padded = makeCase(
        "Padded", Form::TRAIN_RUNNING_SAVED, dims, false, DataType::HALF, DataType::HALF);
    padded.activationStridesOverride = {1032, 64, 8, 1};
    expectRefused(padded);
    // 2^31 elements: past the 32-bit index of the kernels.
    expectRefused(makeCase("Huge",
                           Form::TRAIN_RUNNING_SAVED,
                           {2048, 2048, 8, 64},
                           false,
                           DataType::HALF,
                           DataType::HALF));
    expectRefused(makeCase("Huge",
                           Form::TRAIN_RUNNING_SAVED,
                           {2048, 2048, 8, 64},
                           true,
                           DataType::HALF,
                           DataType::HALF));
}

TEST_F(IntegrationGpuGfx950BatchnormFwdTrainAot, LaunchGuardsRefuseBadBuffersAndScalars)
{
    launchGuardsRefuseBadBuffersAndScalars(makeCase("Guard",
                                                    Form::TRAIN_RUNNING_SAVED,
                                                    {32, 64, 28, 28},
                                                    false,
                                                    DataType::HALF,
                                                    DataType::HALF));
}

INSTANTIATE_TEST_SUITE_P(AotCatalog,
                         IntegrationGpuGfx950BatchnormFwdTrainAot,
                         ::testing::ValuesIn(cases()),
                         [](const auto& info) { return info.param.name; });

} // namespace hip_kernel_provider::kernel_ingestor_engine::integration

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR && HKP_TEST_GFX950_BATCHNORM_FWD_TRAIN_AOT
