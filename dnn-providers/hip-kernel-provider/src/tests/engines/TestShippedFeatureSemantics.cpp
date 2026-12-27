// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <string>

#include <gtest/gtest.h>

#include <hipdnn_plugin_sdk/heuristics/FeatureSemantics.hpp>

#include "ShippedFeatureSemantics.hpp"

namespace
{

// Every trained model the provider's source tree ships (a `.uhd.json` with a
// `features_signature`, read at configure time by cmake/HkpShippedModels.cmake) must record
// the feature semantics revision this build computes. The loader refuses any other: the
// engine reports UNAVAILABLE, logs one line and ranks as if no model shipped, and nothing
// else fails. The census and model-binding suites that load the models run only for the
// engine families a build enables, so this reads the files instead: every family, rocKE
// included, and the DVC-kept models wherever they are pulled.
TEST(TestShippedFeatureSemantics, EveryShippedModelRecordsThisBuildsRevision)
{
    using hipdnn_plugin_sdk::heuristics::FEATURE_SEMANTICS_REVISION;
    const auto expected = std::to_string(FEATURE_SEMANTICS_REVISION);

    ASSERT_FALSE(shipped_feature_semantics::MODELS.empty())
        << "no trained model found under the provider's src/engines; this case checked nothing";
    for(const auto& model : shipped_feature_semantics::MODELS)
    {
        EXPECT_EQ(std::string(model.revision), expected)
            << "dnn-providers/hip-kernel-provider/" << model.path
            << " records trained_against.feature_semantics_revision " << model.revision
            << " (absent means 1), but this build computes revision " << expected
            << ", so the loader refuses the model. Retrain it, or re-stamp it from "
               "projects/hipdnn/tools: python -m uhd_gen restamp <model> --rows-before "
               "<its graphs' rows at the old revision> --rows-after <the same graphs' rows at "
               "this one> --write, or, when you judge the change harmless for the model, "
               "--force --reason \"<why>\" --write (projects/hipdnn/tools/uhd_gen/README.md, "
               "\"Re-stamping a model\").";
    }
}

} // namespace
