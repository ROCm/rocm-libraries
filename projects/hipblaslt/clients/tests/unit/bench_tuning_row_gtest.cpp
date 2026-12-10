// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Host-only unit tests for the row hipblaslt-bench appends to
// HIPBLASLT_TUNING_FILE: ArgumentModel::log_args in argument_model.hpp records
// the winner's SolutionUID beside its index and kernel name. See README.md in
// this directory for the dual-target build and the HostUnit/smoke_ naming.

#include "argument_model.hpp"
#include "client_process.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

namespace
{
    std::vector<std::string> cellsOf(const std::string& line)
    {
        std::vector<std::string> cells;
        std::stringstream        ss(line);
        std::string              cell;
        while(std::getline(ss, cell, ','))
            cells.push_back(cell);
        if(!line.empty() && line.back() == ',')
            cells.emplace_back();
        return cells;
    }

    struct WrittenRow
    {
        std::vector<std::string> names;
        std::vector<std::string> values;

        std::optional<std::string> cell(const std::string& column) const
        {
            for(size_t i = 0; i < names.size() && i < values.size(); i++)
                if(names[i] == column)
                    return values[i];
            return std::nullopt;
        }
    };

    /** The row log_args appends for a winner, read back from the tuning file. */
    WrittenRow writeTuningRow(int32_t solutionIndex, uint64_t solutionUid)
    {
        std::ostringstream pathText;
        pathText << ::testing::TempDir() << "hipblaslt_bench_tuning_row_"
                 << static_cast<long long>(hipblaslt_clients::processId()) << ".txt";
        const std::string path = pathText.str();
        std::remove(path.c_str());

        const char*                      saved = std::getenv("HIPBLASLT_TUNING_FILE");
        const std::optional<std::string> savedValue
            = saved ? std::optional<std::string>(saved) : std::nullopt;
        hipblaslt_clients::setEnv("HIPBLASLT_TUNING_FILE", path.c_str(), 1);

        Arguments arg{};
        arg.init();
        std::string                solutionName = "solution";
        std::string                kernelName   = "kernel";
        std::string                archName     = "gfx950:sramecc+:xnack-";
        std::string                cuNum        = "256";
        hipblaslt_internal_ostream out;
        ArgumentModel<e_transA, e_transB, e_M, e_N, e_K>{}.log_args(HIP_R_32F,
                                                                    out,
                                                                    0,
                                                                    solutionIndex,
                                                                    solutionUid,
                                                                    solutionName,
                                                                    kernelName,
                                                                    archName,
                                                                    cuNum,
                                                                    arg,
                                                                    0,
                                                                    0,
                                                                    1.0,
                                                                    1.0);

        if(savedValue)
            hipblaslt_clients::setEnv("HIPBLASLT_TUNING_FILE", savedValue->c_str(), 1);
        else
            hipblaslt_clients::unsetEnv("HIPBLASLT_TUNING_FILE");

        WrittenRow    row;
        std::ifstream in(path);
        std::string   header, value;
        if(std::getline(in, header) && std::getline(in, value))
        {
            header.erase(0, header.find_first_not_of(' '));
            row.names  = cellsOf(header);
            row.values = cellsOf(value);
        }
        in.close();
        std::remove(path.c_str());
        return row;
    }

    TEST(HostUnitBenchTuningRow, smoke_RowRecordsTheSolutionUid)
    {
        const auto row = writeTuningRow(7, 200);
        ASSERT_EQ(row.names.size(), row.values.size());
        EXPECT_EQ(row.cell("solution_index"), std::optional<std::string>("7"));
        EXPECT_EQ(row.cell("kernel_name"), std::optional<std::string>("kernel"));
        EXPECT_EQ(row.cell("solution_uid"), std::optional<std::string>("0u3E"));
        EXPECT_EQ(row.cell("gcnArchName"), std::optional<std::string>("gfx950:sramecc+:xnack-"));
    }

    // A winner without a UID leaves the cell empty, which the reader takes as
    // no UID; 0u0 is never written.
    TEST(HostUnitBenchTuningRow, smoke_RowWithoutAUidHasAnEmptyCell)
    {
        const auto row = writeTuningRow(7, 0);
        ASSERT_EQ(row.names.size(), row.values.size());
        EXPECT_EQ(row.cell("solution_index"), std::optional<std::string>("7"));
        EXPECT_EQ(row.cell("solution_uid"), std::optional<std::string>(""));
    }
} // namespace
