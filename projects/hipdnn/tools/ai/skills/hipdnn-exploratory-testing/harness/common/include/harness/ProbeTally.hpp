// Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

// harness::ProbeTally: what a probe's configs amounted to in this process.
// Checking off a probe's COVERAGE.md checklist item on an arch needs at least one config of the
// probe executed on that arch. A probe that loops over configs counts each one here and ends with
// HARNESS_REPORT_PROBE_TALLY(tally): it prints one summary line and, when no config executed (every
// one declined, had no engine, or was not run after a device fault), ends the test with GTEST_SKIP
// and that summary, so the outcome is SKIP with a reason, never a PASS. A fault already reported
// with ADD_FAILURE (see DeviceHealth.hpp) keeps the test failed.

#include <gtest/gtest.h>

#include <cstddef>
#include <iostream>
#include <sstream>
#include <string>

namespace harness
{

class ProbeTally
{
public:
    // At least one plan or kernel of the config ran.
    void executed()
    {
        ++configs_;
        ++executed_;
    }
    // The graph was declined (validate, check_support, build) before anything could run.
    void declined()
    {
        ++configs_;
        ++declined_;
    }
    // The arch offers no engine for the config: coverage missing, not a decline.
    void noEngine()
    {
        ++configs_;
        ++noEngine_;
    }
    // Not reached: a device fault earlier in this process (harness::deviceHealthy() was false).
    void notRun()
    {
        ++configs_;
        ++notRun_;
    }

    size_t executedCount() const
    {
        return executed_;
    }

    std::string summary() const
    {
        std::ostringstream s;
        s << "probe tally: configs=" << configs_ << " executed=" << executed_
          << " declined=" << declined_ << " no-engine=" << noEngine_
          << " not-run-after-device-fault=" << notRun_;
        return s.str();
    }

private:
    size_t configs_ = 0;
    size_t executed_ = 0;
    size_t declined_ = 0;
    size_t noEngine_ = 0;
    size_t notRun_ = 0;
};

} // namespace harness

// Call at the end of the test body, after the config loop.
#define HARNESS_REPORT_PROBE_TALLY(tally)                                \
    do                                                                   \
    {                                                                    \
        std::cout << (tally).summary() << "\n";                          \
        if((tally).executedCount() == 0)                                 \
        {                                                                \
            GTEST_SKIP() << (tally).summary() << ": no config executed"; \
        }                                                                \
    } while(0)
