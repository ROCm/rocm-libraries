// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Template probe file. Replace with the lane's probes; every probe name should appear in the
// lane's COVERAGE.md.

#include <harness/Compare.hpp>
#include <harness/DeviceBuffer.hpp>
#include <harness/DeviceHealth.hpp>
#include <harness/Fill.hpp>
#include <harness/Handle.hpp>
#include <harness/ProbeTally.hpp>
#include <harness/Skip.hpp>

#include <hipdnn_frontend.hpp>

#include <gtest/gtest.h>

TEST(Template, HostGraphValidates)
{
    hipdnn_frontend::graph::Graph graph;
    // An empty graph validates cleanly on the host; replace with a real probe.
    EXPECT_TRUE(graph.validate().is_good());
}

TEST(Template, DeviceHandleCreates)
{
    HARNESS_SKIP_IF_NO_DEVICE();
    EXPECT_NO_THROW(harness::makeHandle());
}

// A probe that sweeps configs in one process checks the device after each one and stops at the
// first fault: what a faulted device returns afterwards is not evidence. It counts every config in
// a ProbeTally; a run in which no config executed ends as a SKIP with the tally, so the
// corresponding COVERAGE.md checklist item is never checked off on this arch.
TEST(Template, DeviceConfigSweepStopsAtFirstFault)
{
    HARNESS_SKIP_IF_NO_DEVICE();
    constexpr int configs[] = {1, 2, 3};
    constexpr size_t count = sizeof(configs) / sizeof(configs[0]);

    harness::ProbeTally tally;
    size_t faulted = count;
    for(size_t i = 0; i < count; ++i)
    {
        // Run config `configs[i]` here, then record what it amounted to:
        //   tally.executed();  tally.declined();  tally.noEngine();
        tally.executed();
        if(!harness::deviceHealthy())
        {
            ADD_FAILURE() << "device fault after config " << configs[i];
            faulted = i;
            break;
        }
    }
    for(size_t i = faulted + 1; i < count; ++i)
    {
        GTEST_LOG_(INFO) << "config " << configs[i]
                         << " not run: device fault earlier in this process";
        tally.notRun();
    }
    HARNESS_REPORT_PROBE_TALLY(tally);
}
