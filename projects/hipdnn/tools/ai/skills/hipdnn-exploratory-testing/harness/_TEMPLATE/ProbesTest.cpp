// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Template probe file. Replace with the lane's probes; every probe name should appear in the
// lane's COVERAGE.md.

#include <harness/Compare.hpp>
#include <harness/DeviceBuffer.hpp>
#include <harness/Fill.hpp>
#include <harness/Handle.hpp>
#include <harness/Skip.hpp>

#include <hipdnn_frontend.hpp>

#include <gtest/gtest.h>

TEST(Template, HostGraphValidates)
{
    hipdnn_frontend::graph::Graph graph;
    // An empty graph must be rejected by validate(); replace with a real probe.
    EXPECT_TRUE(graph.validate().is_bad());
}

TEST(Template, DeviceHandleCreates)
{
    HARNESS_SKIP_IF_NO_DEVICE();
    EXPECT_NO_THROW(harness::makeHandle());
}
