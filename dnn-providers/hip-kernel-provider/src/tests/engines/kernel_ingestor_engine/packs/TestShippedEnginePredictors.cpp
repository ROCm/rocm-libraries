// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#ifdef HIPDNN_ENABLE_KERNEL_INGESTOR

#include <iostream>
#include <string>

#include <gtest/gtest.h>

#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#include "ShippedEnginePredictorSources.hpp"
#include "engines/kernel_ingestor_engine/IngestorPacks.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/EnginePredictorCensus.hpp"
#include "tests/engines/kernel_ingestor_engine/packs/IngestorPackTestSupport.hpp"

/**
 * @file TestShippedEnginePredictors.cpp
 * @brief Census of every engine-prediction (L1) model the shard ships, for every
 *        kernel-ingestor engine whatever its family: each one bound for the census
 *        architecture, or under `default`, loads and records the selector revision this build
 *        computes for its engine.
 *
 * GenericEngine refuses an L1 trained against another selector revision (PredictionStatus::
 * UNAVAILABLE) with one log line, and selection then ranks the engine as if no model
 * shipped. The revision digests every ranker, pack kernel and native symbol, so a retrained
 * L2, a recompiled code object or a source change does this silently. This suite fails the
 * build instead, for every engine the build packs: FlyDSL, rocKE when it is enabled, and
 * any family added later, with no list to keep in step. A change to an engine that moves its
 * revision must therefore retrain or restamp that engine's L1s in the same change (by hand,
 * until the engine has its own restamp tool); the failure names the model, what its
 * provenance shows moved, this build's selector document and both fixes
 * (ModelBindingTestSupport.hpp, describeRevisionMismatch).
 *
 * The ASM SDPA engine's L1s are not descriptor sets; TestAsmSdpaEngine holds them to its own
 * revision.
 *
 * The census holds every trained L1 the product root binds for this architecture to being
 * checked: an engine the product pack ships for it whose descriptor set is missing from the
 * shard fails. Engines it does not pack (rocKE with HIPKERNELPROVIDER_ENABLE_ROCKE off, for
 * one) cannot be checked here and are listed as a NOTE, so a run says which shipped models
 * it did not cover. Both tables are generated at configure time
 * (ShippedEnginePredictorSources.hpp): the bindings from the product root's UEDs, and what
 * the pack ships from the packer's own answer. The rules are in EnginePredictorCensus.hpp.
 *
 * A bound model the packed tree lacks (its `model.bin` never pulled) is judged as
 * ModelBindingTestSupport.hpp describes.
 */
namespace
{

using namespace hip_kernel_provider::kernel_ingestor_engine;
using namespace hip_kernel_provider::kernel_ingestor_engine::testing;
namespace sources = shipped_engine_predictor_sources;

TEST(TestShippedEnginePredictors, EveryEnginePredictorThisShardShipsMatchesThisBuild)
{
    const auto arch = hipdnn_data_sdk::utilities::getEnv("HIPDNN_TEST_EXPECTED_ARCH");
    ASSERT_FALSE(arch.empty()) << "a census entry names its architecture";

    const auto compared
        = expectEveryShippedEnginePredictorMatchesThisBuild(discoverDescriptorSets(),
                                                            arch,
                                                            sources::BINDINGS,
                                                            sources::SHIPPED,
                                                            sources::SHIPPED_KNOWN);
    std::cout << "[  NOTE    ] compared the selector revision of " << compared
              << " trained L1 model(s) on " << arch << "; selector documents are in "
              << HKP_SELECTOR_DUMP_DIR << "\n";
}

} // namespace

#endif // HIPDNN_ENABLE_KERNEL_INGESTOR
