// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <memory>

#include <hipdnn_test_sdk/utilities/ReferenceComputePolicy.hpp>

#include "harness/IReferenceExecutors.hpp"

namespace hipdnn_integration_tests
{

/// The real reference executors, built on first use and kept for the run.
///
/// Construction is lazy because a run that never falls back to a reference should
/// not pay for one, and because the GPU executor's registry is only worth building
/// if something asks for it.
///
/// Both executors it builds compute under one ReferenceComputePolicy.
class ReferenceExecutorPool : public IReferenceExecutors
{
public:
    explicit ReferenceExecutorPool(
        hipdnn_test_sdk::utilities::ReferenceComputePolicy policy
        = hipdnn_test_sdk::utilities::ReferenceComputePolicy::AT_LEAST_FLOAT);

    IReferenceGraphExecutor& get(ReferenceExecutorType type) override;

private:
    hipdnn_test_sdk::utilities::ReferenceComputePolicy _policy;
    std::unique_ptr<IReferenceGraphExecutor> _cpu;
    std::unique_ptr<IReferenceGraphExecutor> _gpu;
};

/// The process-wide pool.
///
/// Shared deliberately: a per-test pool would rebuild the GPU plan-builder registry
/// once per bundle, which is exactly what this type exists to stop. Safe to share
/// because the executors hold no per-graph state between calls. GTest runs bodies
/// sequentially, so this needs no lock. Its policy is the one TestConfig carries
/// (--reference-compute / HIPDNN_TEST_REFERENCE_COMPUTE), the default when TestConfig has not
/// been initialized.
std::shared_ptr<IReferenceExecutors> sharedReferenceExecutors();

} // namespace hipdnn_integration_tests
