// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#pragma once

#include <memory>

#include <hipdnn_test_sdk/utilities/ReferenceComputePolicy.hpp>

#include "IReferenceGraphExecutor.hpp"
#include "TestConfig.hpp"

namespace hipdnn_integration_tests
{

class ReferenceGraphExecutorFactory
{
public:
    // The executor of `type`, computing under `policy` (see ReferenceComputePolicy.hpp).
    static std::unique_ptr<IReferenceGraphExecutor>
        create(ReferenceExecutorType type,
               hipdnn_test_sdk::utilities::ReferenceComputePolicy policy
               = hipdnn_test_sdk::utilities::ReferenceComputePolicy::AT_LEAST_FLOAT);
};

} // namespace hipdnn_integration_tests
