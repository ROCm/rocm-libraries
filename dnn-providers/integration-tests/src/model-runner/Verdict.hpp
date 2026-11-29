// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <string>

#include "model-runner/CaseExecutor.hpp"

namespace hipdnn_integration_tests::model_runner
{

struct VerdictResult
{
    std::string verdict;
    std::string detail;
    bool fails = false;
};

// PASS, FAIL, DECLINED, BUILDER_REJECTED, ENGINE_ERROR, REF_UNSUPPORTED, NOT_CHECKED_SIZE,
// REF_ERROR or HARNESS_ERROR. A declined case passes; NOT_CHECKED_SIZE is counted, not failed.
VerdictResult verdictOf(const CaseOutcome& outcome);

} // namespace hipdnn_integration_tests::model_runner
