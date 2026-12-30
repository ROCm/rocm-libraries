// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <array>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include "tests/engines/kernel_ingestor_engine/packs/EnginePredictorCensus.hpp"

/**
 * @file TestEnginePredictorCensus.cpp
 * @brief The census rules of EnginePredictorCensus.hpp on shards built in memory: a shipped
 *        shard only ever holds engines the pack packed with models that match, so nothing
 *        else shows that the census fails when an engine the pack ships is missing, when a
 *        packed UED binds none of the trained L1s the source root binds, or when the binding
 *        table misclassifies a trained L1 as native.
 */
namespace
{

namespace ingestor = hipdnn_plugin_sdk::ingestor;
using hip_kernel_provider::kernel_ingestor_engine::testing::
    expectEveryShippedEnginePredictorMatchesThisBuild;
using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;

constexpr const char* ARCH = "gfx1151";
constexpr const char* ENGINE = "hipkernel:CensusFixture";
constexpr const char* MODEL_ID = "5b7937cb-e04c-4600-9f3f-6435ca510671";

struct Binding
{
    std::string_view engine;
    std::string_view archKey;
    bool trained;
};

struct ShippedEngine
{
    std::string_view arch;
    std::string_view engine;
};

constexpr std::array<Binding, 1> TRAINED{{{ENGINE, ARCH, true}}};
constexpr std::array<Binding, 1> NATIVE{{{ENGINE, ARCH, false}}};
constexpr std::array<ShippedEngine, 1> SHIPS_IT{{{ARCH, ENGINE}}};
constexpr std::array<ShippedEngine, 0> SHIPS_NOTHING{};

class TestEnginePredictorCensus : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        _root = std::filesystem::temp_directory_path()
                / (std::string("hkp_engine_predictor_census_") + info->name() + "_"
                   + std::to_string(std::random_device{}()));
        std::filesystem::remove_all(_root);
        std::filesystem::create_directories(_root);
        std::ofstream(_root / "model.bin") << "weights";
    }

    void TearDown() override
    {
        std::error_code error;
        std::filesystem::remove_all(_root, error);
    }

    /// A set of ENGINE whose UED binds a trained L1 under ARCH that loaded and records the
    /// revision this build computes.
    ingestor::DescriptorSet packedWithItsL1() const
    {
        const auto id = hipdnn_flatbuffers_sdk::utilities::parseUuid(MODEL_ID);
        ingestor::DescriptorSet set;
        set.engine.name = ENGINE;
        set.engine.predictEngine[ARCH] = {id};

        ingestor::HeuristicDescriptor model;
        model.id = id;
        model.baseDir = _root;
        model.modelArtifactPath = (_root / "model.bin").string();
        model.trainedAgainstSelectorRevision = ingestor::engineSelectorRevision(set);
        set.enginePredictionsByMetric["tflops"][ARCH] = model;
        return set;
    }

    std::filesystem::path _root;
    // No packed tree to inspect: a bound model counts as shipped (packedTreeObligesLoad).
    ScopedEnvironmentVariableSetter _noDescriptorRoot{"HIPDNN_DESCRIPTOR_DIR"};
};

TEST_F(TestEnginePredictorCensus, ATrainedL1InTheShardIsCompared)
{
    EXPECT_EQ(expectEveryShippedEnginePredictorMatchesThisBuild(
                  {packedWithItsL1()}, ARCH, TRAINED, SHIPS_IT, true),
              1u);
}

TEST_F(TestEnginePredictorCensus, AnEngineThePackShipsButTheShardLacksFails)
{
    EXPECT_NONFATAL_FAILURE(
        expectEveryShippedEnginePredictorMatchesThisBuild({}, ARCH, TRAINED, SHIPS_IT, true),
        "holds no descriptor set for it");
}

TEST_F(TestEnginePredictorCensus, AnEngineThisBuildDoesNotPackIsOnlyNamed)
{
    EXPECT_EQ(
        expectEveryShippedEnginePredictorMatchesThisBuild({}, ARCH, TRAINED, SHIPS_NOTHING, true),
        0u);
    EXPECT_EQ(expectEveryShippedEnginePredictorMatchesThisBuild({}, ARCH, TRAINED, SHIPS_IT, false),
              0u);
}

TEST_F(TestEnginePredictorCensus, APackedUedBindingNoneOfTheTrainedL1sFails)
{
    ingestor::DescriptorSet set;
    set.engine.name = ENGINE;
    EXPECT_NONFATAL_FAILURE(
        expectEveryShippedEnginePredictorMatchesThisBuild({set}, ARCH, TRAINED, SHIPS_IT, true),
        "binds none there");
}

TEST_F(TestEnginePredictorCensus, ATrainedL1TheTableMarksNativeFails)
{
    EXPECT_NONFATAL_FAILURE(expectEveryShippedEnginePredictorMatchesThisBuild(
                                {packedWithItsL1()}, ARCH, NATIVE, SHIPS_IT, true),
                            "a trained L1 the table misclassified");
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
