// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include <cstddef>
#include <iostream>
#include <mutex>

#include <gtest/gtest.h>

#include "harness/Capture.hpp"
#include "harness/CurrentTestName.hpp"

namespace hipdnn_integration_tests
{

/// Process-wide count of the capture states reportCapture() published, printed in the
/// TEST COVERAGE SUMMARY. main() also reads it to fail a --graph-capture or
/// --graph-capture-first-execute run that verified tests but replayed none of them.
///
/// Like VerifierTally it covers one gtest iteration: CaptureTallyIterationReset clears
/// it as each iteration starts, so it matches the gtest counts printed beside it.
class CaptureTally
{
public:
    struct Counts
    {
        size_t replayed = 0;
        size_t mismatch = 0;
        size_t declined = 0;
        size_t failed = 0;
        size_t allocated = 0;
    };

    static CaptureTally& get()
    {
        static CaptureTally s_instance;
        return s_instance;
    }

    CaptureTally(const CaptureTally&) = delete;
    CaptureTally& operator=(const CaptureTally&) = delete;
    CaptureTally(CaptureTally&&) = delete;
    CaptureTally& operator=(CaptureTally&&) = delete;

    void record(const CaptureResult& result)
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        switch(result.status)
        {
        case CaptureResult::Status::REPLAYED:
            if(result.outputsMismatched)
            {
                ++_counts.mismatch;
            }
            if(result.allocatedDuringCapture)
            {
                ++_counts.allocated;
            }
            if(!result.outputsMismatched && !result.allocatedDuringCapture)
            {
                ++_counts.replayed;
            }
            break;
        case CaptureResult::Status::DECLINED:
            ++_counts.declined;
            break;
        case CaptureResult::Status::FAILED:
        default:
            ++_counts.failed;
            break;
        }
    }

    Counts counts() const
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        return _counts;
    }

    void reset()
    {
        const std::lock_guard<std::mutex> lock(_mutex);
        _counts = {};
    }

private:
    CaptureTally() = default;

    mutable std::mutex _mutex;
    Counts _counts;
};

class CaptureTallyIterationReset : public ::testing::EmptyTestEventListener
{
public:
    void OnTestIterationStart(const ::testing::UnitTest& /*unitTest*/, int /*iteration*/) override
    {
        CaptureTally::get().reset();
    }
};

/// The property key of a first-execute capture in `mode`: one key per mode, so the
/// three captures of one test do not overwrite each other in --gtest_output files.
inline const char* firstExecutePropertyKey(hipStreamCaptureMode mode)
{
    switch(mode)
    {
    case hipStreamCaptureModeGlobal:
        return "graph_capture_global";
    case hipStreamCaptureModeThreadLocal:
        return "graph_capture_thread_local";
    case hipStreamCaptureModeRelaxed:
        return "graph_capture_relaxed";
    default:
        return "graph_capture_unknown_mode";
    }
}

/// Publishes the capture result of the running test: a "[ CAPTURE ]" line on stdout,
/// a property named `propertyKey` in --gtest_output files and a CaptureTally count. A
/// failed capture fails the test; a decline does not, the caller turns it into a skip.
///
/// The Global-mode capture of a --graph-capture-first-execute test runs inside the
/// engine run that produces the test's verdict. A decline or failure there ends the
/// test as skipped or failed before any capture is reported, so it does not appear in
/// the tally's declined or failed counts.
inline void reportCapture(const CaptureResult& result, const char* propertyKey)
{
    CaptureTally::get().record(result);

    const bool allocated
        = result.status == CaptureResult::Status::REPLAYED && result.allocatedDuringCapture;

    const char* state = "replayed";
    switch(result.status)
    {
    case CaptureResult::Status::REPLAYED:
        if(result.outputsMismatched && allocated)
        {
            state = "mismatch,allocated";
        }
        else if(result.outputsMismatched)
        {
            state = "mismatch";
        }
        else if(allocated)
        {
            state = "allocated";
        }
        if(allocated)
        {
            ADD_FAILURE() << "graph capture detected an allocation or free during execute(): "
                          << result.message;
        }
        break;
    case CaptureResult::Status::DECLINED:
        state = "declined";
        break;
    case CaptureResult::Status::FAILED:
        state = "failed";
        ADD_FAILURE() << "graph capture failed: " << result.message;
        break;
    default:
        state = "unknown";
        ADD_FAILURE() << "unknown graph capture status";
        break;
    }

    ::testing::Test::RecordProperty(propertyKey, state);

    auto testName = currentTestName();
    if(testName.empty())
    {
        testName = "<unknown test>";
    }
    std::cout << "[ CAPTURE ] " << testName << ": " << state;
    if(!result.message.empty())
    {
        std::cout << " (" << result.message << ")";
    }
    std::cout << "\n";
}

/// reportCapture() for the --graph-capture lane: records the state as `graph_capture`.
inline void reportCapture(const CaptureResult& result)
{
    reportCapture(result, "graph_capture");
}

} // namespace hipdnn_integration_tests
