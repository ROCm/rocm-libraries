// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <gtest/gtest.h>

#include <sstream>
#include <string>

#include "harness/ArchVerificationGate.hpp"

// NOLINTBEGIN(readability-identifier-naming)

using hipdnn_integration_tests::ArchVerificationGateRequest;
using hipdnn_integration_tests::CaptureSettings;
using hipdnn_integration_tests::evaluateArchVerificationGate;

TEST(TestArchVerificationGate, PassesWhenArchMatchesAndNumericalVerifierRan)
{
    for(const auto& verifierCounts : {
            hipdnn_integration_tests::bundle::VerifierTally::Counts{1, 0, 0, 0, 0},
            hipdnn_integration_tests::bundle::VerifierTally::Counts{0, 1, 0, 0, 0},
            hipdnn_integration_tests::bundle::VerifierTally::Counts{0, 0, 1, 0, 0},
        })
    {
        ArchVerificationGateRequest request;
        request.requireVerifiedOnArch = "gfx1250";
        request.currentArch = "gfx1250";
        request.verifiers = verifierCounts;

        std::ostringstream err;
        EXPECT_EQ(evaluateArchVerificationGate(request, err), 0);
        EXPECT_TRUE(err.str().empty()) << err.str();
    }
}

TEST(TestArchVerificationGate, NormalizesArchSuffixesBeforeComparing)
{
    ArchVerificationGateRequest request;
    request.requireVerifiedOnArch = "gfx1250:xnack-";
    request.currentArch = "gfx1250:sramecc+:xnack-";
    request.verifiers.golden = 1;

    std::ostringstream err;
    EXPECT_EQ(evaluateArchVerificationGate(request, err), 0);
    EXPECT_TRUE(err.str().empty()) << err.str();

    request.verifiers = {};
    EXPECT_NE(evaluateArchVerificationGate(request, err), 0);
    EXPECT_NE(err.str().find("no bundle was verified by a numerical oracle"), std::string::npos);
}

TEST(TestArchVerificationGate, PassesWithoutEnforcementWhenArchDoesNotMatch)
{
    ArchVerificationGateRequest request;
    request.requireVerifiedOnArch = "gfx1250";
    request.currentArch = "gfx942:sramecc+:xnack-";

    std::ostringstream err;
    EXPECT_EQ(evaluateArchVerificationGate(request, err), 0);
    EXPECT_TRUE(err.str().empty()) << err.str();
}

TEST(TestArchVerificationGate, DoesNotMatchWhenEitherArchIsEmpty)
{
    {
        ArchVerificationGateRequest request;
        request.requireVerifiedOnArch = "";
        request.currentArch = "";

        std::ostringstream err;
        EXPECT_EQ(evaluateArchVerificationGate(request, err), 0);
        EXPECT_TRUE(err.str().empty()) << err.str();
    }

    {
        ArchVerificationGateRequest request;
        request.requireVerifiedOnArch = "gfx1250";
        request.currentArch = "";

        std::ostringstream err;
        EXPECT_EQ(evaluateArchVerificationGate(request, err), 0);
        EXPECT_TRUE(err.str().empty()) << err.str();
    }
}

TEST(TestArchVerificationGate, FailsWhenArchMatchesWithoutNumericalVerifier)
{
    ArchVerificationGateRequest request;
    request.requireVerifiedOnArch = "gfx1250";
    request.currentArch = "gfx1250:xnack-";

    std::ostringstream err;
    EXPECT_NE(evaluateArchVerificationGate(request, err), 0);
    EXPECT_NE(err.str().find("no bundle was verified by a numerical oracle"), std::string::npos);
}

TEST(TestArchVerificationGate, ExpectedRejectionsAndNoneDoNotSatisfyNumericalRequirement)
{
    ArchVerificationGateRequest request;
    request.requireVerifiedOnArch = "gfx1250";
    request.currentArch = "gfx1250";
    request.verifiers.rejected = 4;
    request.verifiers.none = 2;

    std::ostringstream err;
    EXPECT_NE(evaluateArchVerificationGate(request, err), 0);
    EXPECT_NE(err.str().find("no bundle was verified by a numerical oracle"), std::string::npos);
}

TEST(TestArchVerificationGate, PassesWithoutFlagEvenWhenNoVerifiersRan)
{
    ArchVerificationGateRequest request;
    request.currentArch = "gfx1250";

    std::ostringstream err;
    EXPECT_EQ(evaluateArchVerificationGate(request, err), 0);
    EXPECT_TRUE(err.str().empty()) << err.str();
}

TEST(TestArchVerificationGate, FailsWhenGraphCaptureEnabledWithoutReplayOnMatchingArch)
{
    ArchVerificationGateRequest request;
    request.requireVerifiedOnArch = "gfx1250";
    request.currentArch = "gfx1250";
    request.verifiers.golden = 2;
    request.graphCapture = CaptureSettings{};
    request.passedTests = 2;

    std::ostringstream err;
    EXPECT_NE(evaluateArchVerificationGate(request, err), 0);
    EXPECT_NE(err.str().find("--graph-capture"), std::string::npos);
    EXPECT_NE(err.str().find("not one graph was captured and replayed"), std::string::npos);
}

TEST(TestArchVerificationGate, FailsWhenGraphCaptureFirstExecuteEnabledWithoutReplay)
{
    CaptureSettings settings;
    settings.firstExecute = true;

    ArchVerificationGateRequest request;
    request.requireVerifiedOnArch = "gfx1250";
    request.currentArch = "gfx1250";
    request.verifiers.rejected = 1;
    request.graphCapture = settings;
    request.passedTests = 1;

    std::ostringstream err;
    EXPECT_NE(evaluateArchVerificationGate(request, err), 0);
    EXPECT_NE(err.str().find("--graph-capture-first-execute"), std::string::npos);
    EXPECT_NE(err.str().find("--require-verified-on-arch"), std::string::npos);
    EXPECT_NE(err.str().find("0 graphs were captured and replayed"), std::string::npos);
}

TEST(TestArchVerificationGate, FailsWhenGraphCaptureEnabledWithCapturablePassesAndZeroReplays)
{
    ArchVerificationGateRequest request;
    request.currentArch = "gfx942";
    request.graphCapture = CaptureSettings{};
    request.verifiers.rejected = 1;
    request.passedTests = 3;

    std::ostringstream err;
    EXPECT_NE(evaluateArchVerificationGate(request, err), 0);
    EXPECT_NE(err.str().find("2 test(s) passed other than expected rejections"), std::string::npos);
}

TEST(TestArchVerificationGate, PassesWhenGraphCaptureEnabledAndReplaySucceeded)
{
    ArchVerificationGateRequest request;
    request.requireVerifiedOnArch = "gfx1250";
    request.currentArch = "gfx1250:xnack-";
    request.verifiers.gpuReference = 1;
    request.graphCapture = CaptureSettings{};
    request.captures.replayed = 1;
    request.passedTests = 1;

    std::ostringstream err;
    EXPECT_EQ(evaluateArchVerificationGate(request, err), 0);
    EXPECT_TRUE(err.str().empty()) << err.str();
}

TEST(TestArchVerificationGate, AllowsGraphCaptureZeroReplaysWhenAllSkippedOnUnmatchedArch)
{
    ArchVerificationGateRequest request;
    request.requireVerifiedOnArch = "gfx1250";
    request.currentArch = "gfx942";
    request.verifiers.rejected = 2;
    request.graphCapture = CaptureSettings{};
    request.passedTests = 2;

    std::ostringstream err;
    EXPECT_EQ(evaluateArchVerificationGate(request, err), 0);
    EXPECT_TRUE(err.str().empty()) << err.str();
}

// NOLINTEND(readability-identifier-naming)
