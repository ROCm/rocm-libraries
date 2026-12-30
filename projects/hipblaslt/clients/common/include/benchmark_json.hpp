// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#pragma once

#include "uniform_check.hpp"
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt_benchmark/benchmark_stats.hpp>
#include <iosfwd>
#include <optional>
#include <string>

struct Arguments;

namespace hipblaslt_bench
{
    struct MeasuredSolution
    {
        int32_t             index;
        uint64_t            uid;
        std::string         name;
        std::string         kernelName; // the main kernel
        std::string         launchNames; // the kernels of one launch, joined with "; "
        int32_t             splitK;
        int32_t             wgm;
        const TimingResult& timing;
        int32_t             coldIters;
        double              gflops;
        double              gbytes;
    };

    struct Validation
    {
        double              cpuUs;
        double              norm;
        double              atol;
        double              rtol;
        double              maxUlp;
        double              avgUlp;
        UniformCheckResult  uniform;
        int64_t             failures;
        std::optional<bool> relaunchesMatch;
    };

    // Writes hipblaslt-bench/1 records, one JSON object per line. measured and
    // error write a record when called, and rejectedTuning writes none. If a run
    // ends without a record, finish writes one failure. It is "rejected" when
    // candidates were dropped and each drop was a support refusal, and "error"
    // otherwise.
    class JsonOutput
    {
    public:
        explicit JsonOutput(std::ostream& output)
            : m_output(output)
        {
        }

        void begin(const Arguments& arg, const hipDeviceProp_t& device);
        void measured(const Arguments&        arg,
                      const MeasuredSolution& solution,
                      const Validation&       checks);
        void rejectedTuning(const Arguments&               arg,
                            const std::string&             message,
                            std::optional<hipblasStatus_t> status = {});
        void error(const std::string& message, std::optional<hipblasStatus_t> status = {});
        void finish();

    private:
        void writeFailure(const char*                    outcome,
                          const std::string&             message,
                          std::optional<hipblasStatus_t> status);

        std::ostream&                  m_output;
        std::string                    m_problem;
        std::string                    m_device;
        std::string                    m_requested;
        std::string                    m_reason;
        std::optional<hipblasStatus_t> m_status;
        // A candidate was dropped for a reason other than a support refusal.
        bool m_dropFailed = false;
        bool m_reported   = false;
    };

    // Set by hipblaslt-bench --output_json, null otherwise.
    inline JsonOutput* json_output = nullptr;
}
