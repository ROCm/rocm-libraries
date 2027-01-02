// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <filesystem>
#include <fstream>
#include <string>

#include <gtest/gtest-spi.h>
#include <gtest/gtest.h>

#include <hipdnn_flatbuffers_sdk/utilities/Uuid.hpp>
#include <hipdnn_plugin_sdk/ingestor/Descriptors.hpp>
#include <hipdnn_plugin_sdk/ingestor/MakeEngine.hpp>
#include <hipdnn_test_sdk/utilities/ScopedEnvironmentVariableSetter.hpp>

#include "tests/engines/kernel_ingestor_engine/packs/ModelBindingTestSupport.hpp"

/**
 * @file TestModelBindingSupport.cpp
 * @brief The stale-L1 check every census shares (expectBoundPredictorMatchesThisBuild), on a
 *        descriptor set built in memory: a shipped census only ever sees L1s that match, so
 *        nothing else shows that a stale one fails, or that the failure offers a restamp only
 *        when the code objects are the ones the model was measured on.
 */
namespace
{

namespace ingestor = hipdnn_plugin_sdk::ingestor;
using hip_kernel_provider::kernel_ingestor_engine::testing::describeRevisionMismatch;
using hip_kernel_provider::kernel_ingestor_engine::testing::expectBoundPredictorMatchesThisBuild;
using hip_kernel_provider::kernel_ingestor_engine::testing::PredictorCheck;
using hipdnn_test_sdk::utilities::ScopedEnvironmentVariableSetter;

constexpr const char* ARCH = "gfx1151";
constexpr const char* METRIC = "tflops";
constexpr const char* MODEL_ID = "3fc52b5e-5da4-4fe2-8a39-c289b2e8c798";
constexpr const char* STALE = "generic-untuned-v1/"
                              "0000000000000000000000000000000000000000000000000000000000000000";
constexpr const char* RESTAMP_OFFER = "the model can be restamped";

class TestModelBindingSupport : public ::testing::Test
{
protected:
    void SetUp() override
    {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        _root = std::filesystem::temp_directory_path()
                / (std::string("hkp_model_binding_support_") + info->name());
        std::filesystem::remove_all(_root);
        std::filesystem::create_directories(_root);
        std::ofstream(_root / "model.bin") << "weights";

        const auto id = hipdnn_flatbuffers_sdk::utilities::parseUuid(MODEL_ID);
        _set.engine.name = "hipkernel:ModelBindingFixture";
        _set.engine.predictEngine[ARCH] = {id};

        ingestor::HeuristicDescriptor model;
        model.id = id;
        model.baseDir = _root;
        model.modelArtifactPath = (_root / "model.bin").string();
        model.trainedAgainstSelectorRevision = ingestor::engineSelectorRevision(_set);
        _set.enginePredictionsByMetric[METRIC][ARCH] = model;
    }

    void TearDown() override
    {
        std::error_code error;
        std::filesystem::remove_all(_root, error);
    }

    ingestor::HeuristicDescriptor& model()
    {
        return _set.enginePredictionsByMetric[METRIC][ARCH];
    }

    std::filesystem::path _root;
    ingestor::DescriptorSet _set;
    // No packed tree to inspect: the bound model counts as shipped (packedTreeObligesLoad).
    ScopedEnvironmentVariableSetter _noDescriptorRoot{"HIPDNN_DESCRIPTOR_DIR"};
};

TEST_F(TestModelBindingSupport, AnL1RecordingTheRevisionThisBuildComputesPasses)
{
    EXPECT_EQ(expectBoundPredictorMatchesThisBuild(_set, METRIC, ARCH), PredictorCheck::COMPARED);
}

TEST_F(TestModelBindingSupport, AnL1RecordingAnotherRevisionFails)
{
    model().trainedAgainstSelectorRevision = STALE;

    auto check = PredictorCheck::NONE_BOUND;
    EXPECT_NONFATAL_FAILURE(check = expectBoundPredictorMatchesThisBuild(_set, METRIC, ARCH),
                            "records another selector revision");
    EXPECT_EQ(check, PredictorCheck::COMPARED);
}

TEST_F(TestModelBindingSupport, ARestampIsOfferedOnlyWhenTheCodeObjectsAreUnchanged)
{
    const auto computed = ingestor::engineSelectorRevision(_set);
    model().trainedAgainstSelectorRevision = STALE;

    model().trainedAgainstCodegenRevision = ingestor::engineCodegenRevision(_set);
    EXPECT_NE(
        describeRevisionMismatch(_set, model(), METRIC, ARCH, computed, "dump").find(RESTAMP_OFFER),
        std::string::npos);

    model().trainedAgainstCodegenRevision = "generic-codegen-v1/other";
    EXPECT_EQ(
        describeRevisionMismatch(_set, model(), METRIC, ARCH, computed, "dump").find(RESTAMP_OFFER),
        std::string::npos);

    model().trainedAgainstCodegenRevision.clear();
    EXPECT_EQ(
        describeRevisionMismatch(_set, model(), METRIC, ARCH, computed, "dump").find(RESTAMP_OFFER),
        std::string::npos);
}

TEST_F(TestModelBindingSupport, SiblingArchL2UpdatesDoNotInvalidateTargetArchL1)
{
    ingestor::KernelDescriptorPack pack;
    pack.arch = {ARCH};
    _set.packs.push_back(std::move(pack));

    ingestor::HeuristicDescriptor ownL2;
    ownL2.id = hipdnn_flatbuffers_sdk::utilities::parseUuid("11111111-1111-4111-8111-111111111111");
    ownL2.adapter = ingestor::UhdAdapter::TREE_DATA;
    ownL2.modelHash = std::string(64, 'a');
    _set.heuristicsByMetric[""][ARCH] = ownL2;

    ingestor::HeuristicDescriptor defaultL2 = ownL2;
    defaultL2.id
        = hipdnn_flatbuffers_sdk::utilities::parseUuid("22222222-2222-4222-8222-222222222222");
    defaultL2.modelHash = std::string(64, 'b');
    _set.heuristicsByMetric[""]["default"] = defaultL2;
    _set.heuristic = defaultL2;

    model().trainedAgainstSelectorRevision = ingestor::engineSelectorRevision(_set);
    EXPECT_EQ(expectBoundPredictorMatchesThisBuild(_set, METRIC, ARCH), PredictorCheck::COMPARED);

    // Adding, updating, or marking unavailable a sibling-arch L2 keeps ARCH's L1 valid.
    ingestor::HeuristicDescriptor siblingL2 = ownL2;
    siblingL2.id
        = hipdnn_flatbuffers_sdk::utilities::parseUuid("33333333-3333-4333-8333-333333333333");
    siblingL2.modelHash = std::string(64, 'c');
    _set.heuristicsByMetric[""]["gfx950"] = siblingL2;
    _set.unavailableHeuristicArches[""].insert("gfx90a");
    EXPECT_EQ(expectBoundPredictorMatchesThisBuild(_set, METRIC, ARCH), PredictorCheck::COMPARED);

    _set.heuristicsByMetric[""]["gfx950"].modelHash = std::string(64, 'd');
    EXPECT_EQ(expectBoundPredictorMatchesThisBuild(_set, METRIC, ARCH), PredictorCheck::COMPARED);

    // Updating ARCH's own L2 invalidates ARCH's L1.
    _set.heuristicsByMetric[""][ARCH].modelHash = std::string(64, 'e');
    EXPECT_NONFATAL_FAILURE(expectBoundPredictorMatchesThisBuild(_set, METRIC, ARCH),
                            "records another selector revision");
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
