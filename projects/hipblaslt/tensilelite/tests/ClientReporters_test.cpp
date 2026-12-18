// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Unit tests for the client's result reporters and run listeners: CSVStackFile,
// ResultFileReporter, LibraryUpdateReporter, ProgressListener, PerformanceReporter,
// MetaRunListener and the program-options parser. Each is driven directly with the
// callbacks the benchmark loop in client/main.cpp would issue and checked against the
// output it writes or the values it reports.

#include <gtest/gtest.h>

#include <Tensile/ContractionProblem.hpp>
#include <Tensile/ContractionSolution.hpp>
#include <Tensile/FusedA2A.hpp>
#include <Tensile/PerformanceMetricTypes.hpp>

#include "CSVStackFile.hpp"
#include "LibraryUpdateReporter.hpp"
#include "ResultFileReporter.hpp"
// Not self-contained: needs ResultReporter from the header above.
#include "MetaResultReporter.hpp"
#include "MetaRunListener.hpp"
#include "PerformanceReporter.hpp"
#include "ProgramOptions.hpp"
#include "ProgressListener.hpp"
#include "ResultReporter.hpp"
#include "TimingEvents.hpp"
#include "TimingInstrumentation.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

#include <unistd.h>

using namespace TensileLite;
using namespace TensileLite::Client;
namespace fs = std::filesystem;

namespace
{
    // Records every value reported to it, keyed by result key, as a string.
    class RecordingReporter : public ResultReporter
    {
    public:
        void reportValue_string(std::string const& key, std::string const& value) override
        {
            record(key, value);
        }
        void reportValue_uint(std::string const& key, uint64_t value) override
        {
            record(key, std::to_string(value));
        }
        void reportValue_int(std::string const& key, int64_t value) override
        {
            record(key, std::to_string(value));
        }
        void reportValue_double(std::string const& key, double value) override
        {
            doubles[key] = value;
            std::ostringstream ss;
            ss << value;
            record(key, ss.str());
        }
        void reportValue_sizes(std::string const& key, std::vector<size_t> const& value) override
        {
            sizes[key] = value;
            record(key, "sizes");
        }
        void reportValue_vecOfSizes(std::string const&                      key,
                                    std::vector<std::vector<size_t>> const& value) override
        {
            vecOfSizes[key] = value;
            record(key, "vecOfSizes");
        }
        void finalizeReport() override {}

        std::map<std::string, std::string>                      values;
        std::map<std::string, double>                           doubles;
        std::map<std::string, std::vector<size_t>>              sizes;
        std::map<std::string, std::vector<std::vector<size_t>>> vecOfSizes;
        std::vector<std::string>                                keys;

    private:
        void record(std::string const& key, std::string const& value)
        {
            values[key] = value;
            keys.push_back(key);
        }
    };

    // A problem that is neither a GEMM nor a grouped GEMM.
    struct ReporterUnknownProblem : public ContractionProblem
    {
        ReporterUnknownProblem()
            : ContractionProblem(0)
        {
        }
        std::string description() const override
        {
            return "odd";
        }
        std::vector<ConstantDescriptor> const constants() const override
        {
            return {};
        }
    };

    struct TempDir
    {
        fs::path path;
        TempDir()
        {
            path = fs::temp_directory_path()
                   / fs::path("tensilelite-reporters-"
                              + std::to_string(static_cast<long long>(getpid())) + "-"
                              + ::testing::UnitTest::GetInstance()->current_test_info()->name());
            fs::create_directories(path);
        }
        ~TempDir()
        {
            std::error_code ec;
            fs::remove_all(path, ec);
        }
    };

    std::string readFile(fs::path const& p)
    {
        std::ifstream      f(p);
        std::ostringstream ss;
        ss << f.rdbuf();
        return ss.str();
    }

    std::vector<std::string> splitLines(std::string const& s)
    {
        std::vector<std::string> out;
        std::istringstream       in(s);
        std::string              line;
        while(std::getline(in, line))
            out.push_back(line);
        return out;
    }

    // Splits a row written by CSVStackFile with the default ", " separator (values here
    // carry no separators of their own).
    std::vector<std::string> splitRow(std::string const& line)
    {
        std::vector<std::string> out;
        std::string::size_type   pos = 0;
        for(;;)
        {
            auto next = line.find(", ", pos);
            if(next == std::string::npos)
            {
                out.push_back(line.substr(pos));
                break;
            }
            out.push_back(line.substr(pos, next - pos));
            pos = next + 2;
        }
        return out;
    }

    // Header -> value for each data row of a CSV results file. Every row must have exactly
    // one value per header column.
    std::vector<std::map<std::string, std::string>> readCsv(fs::path const& p)
    {
        auto lines = splitLines(readFile(p));
        std::vector<std::map<std::string, std::string>> rows;
        if(lines.empty())
            return rows;
        auto header = splitRow(lines[0]);
        for(size_t i = 1; i < lines.size(); i++)
        {
            auto cols = splitRow(lines[i]);
            if(cols.size() != header.size())
                ADD_FAILURE() << "row " << i << " of " << p << " has " << cols.size()
                              << " columns but the header has " << header.size();
            std::map<std::string, std::string> row;
            for(size_t c = 0; c < header.size() && c < cols.size(); c++)
                row[header[c]] = cols[c];
            rows.push_back(row);
        }
        return rows;
    }

    ContractionProblemGemm makeGemm(size_t m, size_t n, size_t k, double beta = 0.0)
    {
        return ContractionProblemGemm::GEMM(false, false, m, n, k, m, k, m, beta, false, 1);
    }
}

// ===========================================================================
// CSVStackFile
// ===========================================================================

TEST(CSVStackFileOutput, EscapesSeparatorsNewlinesAndQuotes)
{
    std::ostringstream out;
    CSVStackFile       csv(out, ";");
    csv.setHeaderForKey("x", "x");
    csv.setHeaderForKey("y", "y");
    csv.setHeaderForKey("z", "z");
    csv.setHeaderForKey("w", "w");
    csv.setHeaderForKey("v", "v");
    csv.setHeaderForKey("u", "u");
    csv.setValueForKey("x", std::string("a,b"));
    csv.setValueForKey("y", std::string("say \"hi\""));
    csv.setValueForKey("z", std::string("line1\nline2"));
    csv.setValueForKey("w", std::string("plain"));
    // The separator in use here, and a carriage return.
    csv.setValueForKey("v", std::string("a;b"));
    csv.setValueForKey("u", std::string("cr\rx"));
    csv.writeCurrentRow();
    EXPECT_EQ(out.str(),
              "x;y;z;w;v;u\n"
              "\"a,b\";\"say \"\"hi\"\"\";\"line1\nline2\";plain;\"a;b\";\"cr\rx\"\n");
}

TEST(CSVStackFileOutput, PushPopRestoresTheSavedRow)
{
    std::ostringstream out;
    CSVStackFile       csv(out);
    csv.setHeaderForKey("p", "p");
    csv.setHeaderForKey("s", "s");
    csv.setValueForKey("p", std::string("prob"));
    csv.push();
    csv.setValueForKey("s", std::string("sol1"));
    // With a saved row on the stack, writing restores it rather than clearing.
    csv.writeCurrentRow();
    EXPECT_EQ(csv.readValueFromKey("p"), "prob");
    EXPECT_EQ(csv.readValueFromKey("s"), "");
    csv.setValueForKey("s", std::string("sol2"));
    csv.writeCurrentRow();
    csv.setValueForKey("p", std::string("changed"));
    csv.pop();
    EXPECT_EQ(csv.readValueFromKey("p"), "prob");
    csv.writeCurrentRow();
    EXPECT_EQ(csv.readValueFromKey("p"), ""); // stack empty again: row cleared
    EXPECT_EQ(out.str(), "p, s\nprob, sol1\nprob, sol2\nprob, \n");
}

TEST(CSVStackFileOutput, ReadCurrentRowWritesHeaderAndCopiesOnlyHeaderedKeys)
{
    auto         stream = std::make_shared<std::ostringstream>();
    CSVStackFile csv(std::static_pointer_cast<std::ostream>(stream));
    csv.setHeaderForKey("k1", "K1");
    csv.setHeaderForKey("k2", "K2");
    csv.setValueForKey("k1", std::string("x,y"));
    csv.setValueForKey("other", std::string("ignored"));

    std::unordered_map<std::string, std::string> row;
    csv.readCurrentRow(row);
    EXPECT_EQ(stream->str(), "K1, K2\n");
    ASSERT_EQ(row.size(), 2u);
    // Values come back as they were set; quoting is applied only when a row is written.
    EXPECT_EQ(row["k1"], "x,y");
    EXPECT_EQ(row["k2"], "");

    csv.clearCurrentRow();
    EXPECT_EQ(csv.readValueFromKey("k1"), "");
    // The header is not written a second time.
    csv.writeCurrentRow();
    EXPECT_EQ(stream->str(), "K1, K2\n, \n");

    // A row that was read can be set again and written: it is quoted exactly once.
    for(auto const& kv : row)
        csv.setValueForKey(kv.first, kv.second);
    csv.writeCurrentRow();
    EXPECT_EQ(stream->str(), "K1, K2\n, \n\"x,y\", \n");
}

// ===========================================================================
// ResultFileReporter
// ===========================================================================

namespace
{
    // Reports one solution the way BenchmarkTimer and the validators do.
    void reportSolution(ResultReporter&    r,
                        std::string const& name,
                        int64_t            index,
                        std::string const& validation,
                        double             tilesPerCu,
                        double             totalGran,
                        double             timeUs,
                        double             gbps,
                        std::string const& speedKey,
                        double             speed)
    {
        r.preSolution(nullptr);
        r.report(ResultKey::SolutionName, name);
        r.report(ResultKey::SolutionIndex, index);
        r.report(ResultKey::TilesPerCu, tilesPerCu);
        r.report(ResultKey::TotalGranularity, totalGran);
        r.report(ResultKey::Validation, validation);
        r.report(ResultKey::TimeUS, timeUs);
        r.report(ResultKey::GbpsBW, gbps);
        r.report(speedKey, speed);
        r.postSolution();
    }
}

TEST(ResultFileReporterOutput, ExtraColumnsTrackTheWinnerAndInvalidSolutions)
{
    TempDir tmp;
    auto    file = tmp.path / "results.csv";
    {
        ResultFileReporter r(
            file.string(), true, false, PerformanceMetric::DeviceEfficiency, true);
        r.preProblem(nullptr);
        r.report(ResultKey::ProblemIndex, int64_t(0));
        r.report(ResultKey::ProblemSizes, std::vector<size_t>{64, 32, 1, 16});
        r.report(ResultKey::LDA, uint64_t(64));
        r.report(ResultKey::LDB, uint64_t(16));
        r.report(ResultKey::LDC, uint64_t(64));
        r.report(ResultKey::LDD, uint64_t(64));
        r.report(ResultKey::World, int64_t(4));
        r.report(ResultKey::FusedA2AExtent, int64_t(2048));
        r.report(ResultKey::TotalFlops, 65536.0);

        reportSolution(r, "solA", 0, "PASSED", 2.0, 0.5, 10.0, 100.0, ResultKey::SpeedGFlops, 50.0);
        // Failed validation: speed -1, timings and bandwidth ignored.
        reportSolution(
            r, "solB", 1, "FAILED", 3.0, 0.75, 1.0, 999.0, ResultKey::SpeedGFlops, 999.0);
        // Faster and valid: the new winner. A NaN bandwidth is ignored.
        reportSolution(
            r, "solC", 2, "NO_CHECK", 4.0, 0.9, 5.0, std::nan(""), ResultKey::SpeedGFlops, 100.0);
        // Slower valid solution with a NaN time does not change the winner.
        reportSolution(
            r, "solD", 3, "PASSED", 5.0, 0.1, std::nan(""), 1.0, ResultKey::SpeedGFlops, 20.0);
        r.postProblem();

        // Second problem: the first solution has no time and no bandwidth (NaN). Neither
        // is taken as the fastest; the time, tiles and granularity come from the next one.
        r.preProblem(nullptr);
        r.report(ResultKey::ProblemIndex, int64_t(1));
        r.report(ResultKey::ProblemSizes, std::vector<size_t>{64, 32, 1, 16});
        reportSolution(r,
                       "solA",
                       0,
                       "PASSED",
                       2.0,
                       0.5,
                       std::nan(""),
                       std::nan(""),
                       ResultKey::SpeedGFlops,
                       20.0);
        reportSolution(r, "solB", 1, "PASSED", 3.0, 0.75, 8.0, 40.0, ResultKey::SpeedGFlops, 30.0);
        r.postProblem();
        r.finalizeReport();
    }

    auto rows = readCsv(file);
    ASSERT_EQ(rows.size(), 2u);
    {
        auto& second = rows[1];
        EXPECT_EQ(second["GFlops"], "1");
        EXPECT_EQ(second["solA"], "20");
        EXPECT_EQ(second["solB"], "30");
        EXPECT_EQ(second["solC"], "");
        EXPECT_EQ(second["solD"], "");
        EXPECT_EQ(second["GbpsBW"], "40");
        EXPECT_EQ(second["WinnerName"], "solB");
        EXPECT_EQ(second["WinnerIdx"], "1");
        EXPECT_EQ(second["WinnerGFlops"], "30");
        EXPECT_EQ(second["WinnerTimeUS"], "8");
        EXPECT_EQ(second["TilesPerCu"], "3");
        EXPECT_EQ(second["TotalGranularity"], "0.75");
    }
    auto& row = rows[0];
    EXPECT_EQ(row["GFlops"], "0"); // the problem-index column
    EXPECT_EQ(row["SizeI"], "64");
    EXPECT_EQ(row["SizeJ"], "32");
    EXPECT_EQ(row["SizeK"], "1");
    EXPECT_EQ(row["SizeL"], "16");
    EXPECT_EQ(row["LDA"], "64");
    EXPECT_EQ(row["LDB"], "16");
    EXPECT_EQ(row["LDC"], "64");
    EXPECT_EQ(row["LDD"], "64");
    EXPECT_EQ(row["World"], "4");
    EXPECT_EQ(row["A2AExtent"], "2048");
    EXPECT_EQ(row["TotalFlops"], "65536");
    EXPECT_EQ(row["GbpsBW"], "100");
    EXPECT_EQ(row["solA"], "50");
    EXPECT_EQ(row["solB"], "-1");
    EXPECT_EQ(row["solC"], "100");
    EXPECT_EQ(row["solD"], "20");
    EXPECT_EQ(row["WinnerName"], "solC");
    EXPECT_EQ(row["WinnerIdx"], "2");
    EXPECT_EQ(row["WinnerGFlops"], "100");
    EXPECT_EQ(row["WinnerTimeUS"], "5");
    EXPECT_EQ(row["TilesPerCu"], "4");
    EXPECT_EQ(row["TotalGranularity"], "0.9");
}

TEST(ResultFileReporterOutput, CUEfficiencyMergesRepeatedProblems)
{
    TempDir tmp;
    auto    file = tmp.path / "results.csv";
    {
        ResultFileReporter r(file.string(), true, true, PerformanceMetric::CUEfficiency, false);
        // Problem 0 twice (two benchmark runs) and problem 1 once.
        struct Run
        {
            int64_t problem;
            double  speedA;
            double  speedB;
            double  gbps;
            double  tilesB;
            double  granB;
        };
        // The second run of problem 0 is slower overall, with larger tiles and granularity
        // for its own fastest solution.
        for(auto const& run : {Run{0, 10.0, 30.0, 5.0, 2.0, 0.25},
                               Run{1, 1.0, 2.0, 1.0, 2.0, 0.25},
                               Run{0, 20.0, 25.0, 3.0, 6.0, 0.75}})
        {
            r.report(ResultKey::ProblemIndex, run.problem);
            r.report(ResultKey::ProblemSizes,
                     std::vector<std::vector<size_t>>{{16, 16, 1, 16}, {32, 32, 1, 32}});
            r.report(ResultKey::LDA, uint64_t(16));
            r.report(ResultKey::TotalFlops, 8192.0);
            reportSolution(r,
                           "solA",
                           0,
                           "PASSED",
                           1.0,
                           0.5,
                           100.0 / run.speedA,
                           run.gbps,
                           ResultKey::SpeedGFlopsPerCu,
                           run.speedA);
            reportSolution(r,
                           "solB",
                           1,
                           "PASSED",
                           run.tilesB,
                           run.granB,
                           100.0 / run.speedB,
                           run.gbps,
                           ResultKey::SpeedGFlopsPerCu,
                           run.speedB);
            // Speed in the other metric is just another column, not a per-solution value.
            r.report(ResultKey::SpeedGFlops, 1.0e6);
            r.postProblem();
        }
        r.finalizeReport();
    }

    auto rows = readCsv(file);
    ASSERT_EQ(rows.size(), 2u);
    // Rows come out ordered by problem index.
    auto& p0 = rows[0];
    auto& p1 = rows[1];
    EXPECT_EQ(p0["GFlopsPerCU"], "0");
    EXPECT_EQ(p1["GFlopsPerCU"], "1");
    // Merged: the best value of each solution over both runs.
    EXPECT_EQ(p0["solA"], "20");
    EXPECT_EQ(p0["solB"], "30");
    EXPECT_EQ(p0["GbpsBW"], "5");
    EXPECT_EQ(p0["WinnerName"], "solB");
    EXPECT_EQ(p0["WinnerGFlops"], "30");
    // The winner's own time, tiles and granularity (first run), not the later run's.
    EXPECT_EQ(p0["WinnerIdx"], "1");
    EXPECT_EQ(p0["WinnerTimeUS"], "3.33333"); // 100 / 30 at the file's 6 significant digits
    EXPECT_EQ(p0["TilesPerCu"], "2");
    EXPECT_EQ(p0["TotalGranularity"], "0.25");
    EXPECT_EQ(p0["SizeI"], "16");
    EXPECT_EQ(p1["solA"], "1");
    EXPECT_EQ(p1["solB"], "2");
    EXPECT_EQ(p1["WinnerName"], "solB");
    EXPECT_EQ(p1["WinnerTimeUS"], "50");
    EXPECT_EQ(p1["TilesPerCu"], "2");
    EXPECT_EQ(p1["TotalGranularity"], "0.25");
}

TEST(ResultFileReporterOutput, MergeComparesFractionalGFlops)
{
    // Two runs of one problem, both timing the same two solutions, with speeds that
    // differ only after the decimal point.
    TempDir tmp;
    auto    file = tmp.path / "results.csv";
    {
        ResultFileReporter r(
            file.string(), true, true, PerformanceMetric::DeviceEfficiency, false);
        struct Run
        {
            double speedA;
            double timeA;
            double speedB;
            double timeB;
            double gbps;
        };
        // Run 1: solB is the faster one. Run 2: solA is, and beats run 1's best.
        for(auto const& run : {Run{10.2, 8.0, 10.4, 7.0, 5.25}, Run{10.7, 6.5, 10.1, 9.0, 5.75}})
        {
            r.report(ResultKey::ProblemIndex, int64_t(3));
            r.report(ResultKey::ProblemSizes, std::vector<size_t>{4, 4, 1, 4});
            r.report(ResultKey::LDA, uint64_t(4));
            r.report(ResultKey::LDB, uint64_t(5));
            r.report(ResultKey::LDC, uint64_t(6));
            r.report(ResultKey::LDD, uint64_t(7));
            r.report(ResultKey::TotalFlops, 128.0);
            reportSolution(r,
                           "solA",
                           0,
                           "PASSED",
                           3.0,
                           0.5,
                           run.timeA,
                           run.gbps,
                           ResultKey::SpeedGFlops,
                           run.speedA);
            reportSolution(r,
                           "solB",
                           1,
                           "PASSED",
                           2.0,
                           0.25,
                           run.timeB,
                           run.gbps,
                           ResultKey::SpeedGFlops,
                           run.speedB);
            r.postProblem();
        }
        r.finalizeReport();
    }

    // One header line and one merged row, with the same columns.
    auto lines = splitLines(readFile(file));
    ASSERT_EQ(lines.size(), 2u);
    EXPECT_EQ(splitRow(lines[0]).size(), 19u);
    EXPECT_EQ(splitRow(lines[1]).size(), 19u);

    auto rows = readCsv(file);
    ASSERT_EQ(rows.size(), 1u);
    auto& row = rows[0];
    EXPECT_EQ(row.size(), 19u);
    EXPECT_EQ(row["GFlops"], "3"); // the problem-index column
    EXPECT_EQ(row["SizeI"], "4");
    EXPECT_EQ(row["SizeJ"], "4");
    EXPECT_EQ(row["SizeK"], "1");
    EXPECT_EQ(row["SizeL"], "4");
    EXPECT_EQ(row["LDA"], "4");
    EXPECT_EQ(row["LDB"], "5");
    EXPECT_EQ(row["LDC"], "6");
    EXPECT_EQ(row["LDD"], "7");
    EXPECT_EQ(row["TotalFlops"], "128");
    EXPECT_EQ(row["GbpsBW"], "5.75");
    // Each solution keeps its best speed over the two runs.
    EXPECT_EQ(row["solA"], "10.7");
    EXPECT_EQ(row["solB"], "10.4");
    // The winner and everything describing it come from the run with the best speed.
    EXPECT_EQ(row["WinnerName"], "solA");
    EXPECT_EQ(row["WinnerIdx"], "0");
    EXPECT_EQ(row["WinnerGFlops"], "10.7");
    EXPECT_EQ(row["WinnerTimeUS"], "6.5");
    EXPECT_EQ(row["TilesPerCu"], "3");
    EXPECT_EQ(row["TotalGranularity"], "0.5");
}

// ===========================================================================
// LibraryUpdateReporter
// ===========================================================================

TEST(LibraryUpdateReporterOutput, WritesFastestPassingSolutionPerProblem)
{
    std::ostringstream    out;
    LibraryUpdateReporter r(out, true);

    r.report(ResultKey::ProblemSizes, std::vector<size_t>{1, 2, 3, 4});
    r.report(ResultKey::SolutionLibraryIndex, int64_t(7));
    r.report(ResultKey::SolutionName, std::string("k7"));
    r.report(ResultKey::Validation, std::string("PASSED"));
    r.report(ResultKey::SpeedGFlops, 12.5);
    r.postSolution();

    // Faster, but failed validation.
    r.report(ResultKey::SolutionLibraryIndex, uint64_t(8));
    r.report(ResultKey::SolutionName, std::string("k8"));
    r.report(ResultKey::Validation, std::string("FAILED"));
    r.report(ResultKey::SpeedGFlops, 100.0);
    r.postSolution();

    r.report(ResultKey::SolutionLibraryIndex, 9);
    r.report(ResultKey::SolutionName, std::string("k9"));
    r.report(ResultKey::Validation, std::string("NO_CHECK"));
    r.report(ResultKey::SpeedGFlops, 13.0);
    r.report(ResultKey::TimeUS, 1.0); // irrelevant key
    r.postSolution();

    // Valid but slower.
    r.report(ResultKey::SolutionLibraryIndex, 10);
    r.report(ResultKey::Validation, std::string("PASSED"));
    r.report(ResultKey::SpeedGFlops, 1.0);
    r.postSolution();
    r.postProblem();

    // A problem with no valid solution, sizes reported as a group.
    r.report(ResultKey::ProblemSizes, std::vector<std::vector<size_t>>{{5, 6, 7, 8}, {9, 9, 9, 9}});
    r.report(ResultKey::SolutionLibraryIndex, 11);
    r.report(ResultKey::Validation, std::string("FAILED"));
    r.report(ResultKey::SpeedGFlops, 99.0);
    r.postSolution();
    r.postProblem();
    r.finalizeReport();

    EXPECT_EQ(out.str(),
              "  - - [1, 2, 3, 4]\n"
              "    - [9, 13] # k9\n"
              "# [5, 6, 7, 8] no valid solutions.\n");
}

TEST(LibraryUpdateReporterOutput, NullStreamIsRejected)
{
    // A reporter cannot be built on a null owned stream.
    EXPECT_THROW(LibraryUpdateReporter(std::shared_ptr<std::ostream>(), false),
                 std::runtime_error);
}

TEST(LibraryUpdateReporterOutput, DefaultWritesToFileOrReturnsNull)
{
    po::variables_map args;
    args["library-update-file"].value()    = std::string();
    args["library-update-comment"].value() = true;
    EXPECT_EQ(LibraryUpdateReporter::Default(args), nullptr);

    TempDir tmp;
    auto    file                        = tmp.path / "update.yaml";
    args["library-update-file"].value() = file.string();
    {
        auto r = LibraryUpdateReporter::Default(args);
        ASSERT_NE(r, nullptr);
        r->report(ResultKey::ProblemSizes, std::vector<size_t>{3, 3, 1, 3});
        r->report(ResultKey::SolutionLibraryIndex, 1);
        r->report(ResultKey::SolutionName, std::string("only"));
        r->report(ResultKey::Validation, std::string("PASSED"));
        r->report(ResultKey::SpeedGFlops, 2.0);
        r->postSolution();
        r->postProblem();
        r->finalizeReport();
    }
    EXPECT_EQ(readFile(file), "  - - [3, 3, 1, 3]\n    - [1, 2] # only\n");
}

// ===========================================================================
// ProgressListener
// ===========================================================================

namespace
{
    po::variables_map progressArgs(bool selectionOnly)
    {
        po::variables_map args;
        args["selection-only"].value() = selectionOnly;
        return args;
    }
}

TEST(ProgressListenerReports, ReportsBiasAndFusedA2AFields)
{
    auto             reporter = std::make_shared<RecordingReporter>();
    ProgressListener l(progressArgs(false));
    l.setReporter(reporter);

    auto problem = makeGemm(128, 64, 32);
    problem.setUseBias(1);
    problem.setBias(rocisa::DataType::Float, 64, 0, false, ContractionProblemGemm::TENSOR::D, 1);
    problem.setFusedA2A(FusedA2A::GemmA2A);
    problem.setWorld(4);
    problem.setFusedA2AExtent(2048);
    l.preProblem(&problem);

    EXPECT_EQ(reporter->values.at(ResultKey::BiasType), "Float");
    EXPECT_EQ(reporter->values.at(ResultKey::FactorDim), "1");
    EXPECT_EQ(reporter->values.at(ResultKey::World), "4");
    EXPECT_EQ(reporter->values.at(ResultKey::FusedA2AExtent), "2048");
}

TEST(ProgressListenerReports, RejectsUnknownProblemKind)
{
    auto             reporter = std::make_shared<RecordingReporter>();
    ProgressListener l(progressArgs(false));
    l.setReporter(reporter);
    ReporterUnknownProblem odd;
    EXPECT_THROW(l.preProblem(&odd), std::runtime_error);
}

// ===========================================================================
// PerformanceReporter (reads the properties of a real device)
// ===========================================================================

namespace
{
    bool haveDevice()
    {
        int n = 0;
        return hipGetDeviceCount(&n) == hipSuccess && n > 0;
    }

    // PerformanceReporter writes the process-wide PerfModel; restore it afterwards.
    struct PerfModelGuard
    {
        PerfModel saved = perf;
        ~PerfModelGuard()
        {
            perf = saved;
        }
    };
}

TEST(PerformanceReporterReports, TracksClocksAndPerfModel)
{
    if(!haveDevice())
        GTEST_SKIP() << "needs a device";
    PerfModelGuard guard;

    PerformanceReporter r(0, 0.5, 0.25, 2.0, 0.8);
    EXPECT_GT(r.getNumCUs(), 0);
    EXPECT_DOUBLE_EQ(r.getL2ReadHits(), 0.5);
    EXPECT_DOUBLE_EQ(r.getL2WriteHits(), 0.25);
    EXPECT_DOUBLE_EQ(r.getL2ReadBwMultiplier(), 2.0);
    EXPECT_DOUBLE_EQ(r.getReadEff(), 0.8);
    EXPECT_EQ(perf.CUs, r.getNumCUs());
    EXPECT_DOUBLE_EQ(perf.l2ReadHitRate, 0.5);
    EXPECT_DOUBLE_EQ(perf.l2WriteHitRate, 0.25);
    EXPECT_DOUBLE_EQ(perf.l2ReadBwMul, 2.0);
    EXPECT_DOUBLE_EQ(perf.readEff, 0.8);
    EXPECT_TRUE(std::isnan(r.getClockMhz()));
    EXPECT_TRUE(std::isnan(r.getMemClockMhz()));

    r.report(ResultKey::ClockRateSys, 2100.0);
    EXPECT_DOUBLE_EQ(r.getClockMhz(), 2100.0);
    EXPECT_DOUBLE_EQ(perf.clock, 2100.0);

    r.report(ResultKey::ClockRateMem, uint64_t(1300));
    EXPECT_DOUBLE_EQ(r.getMemClockMhz(), 1300.0);
    EXPECT_DOUBLE_EQ(perf.memClock, 1300.0);
    EXPECT_DOUBLE_EQ(r.getMemBandwidthMBps(), perf.memBandwidthMBps);
    EXPECT_FALSE(std::isnan(r.getMemBandwidthMBps()));
    // Bandwidth is the device's memory bus width (in whole units of 1024 bits) times the
    // memory clock.
    hipDeviceProp_t props;
    ASSERT_EQ(hipGetDeviceProperties(&props, 0), hipSuccess);
    EXPECT_DOUBLE_EQ(r.getMemBandwidthMBps(), (props.memoryBusWidth / 1024) * 1300.0);

    // Other keys and value kinds are accepted and ignored.
    r.report(ResultKey::TempEdge, 50.0);
    r.report(ResultKey::DeviceIndex, 0);
    r.report(ResultKey::SolutionName, std::string("x"));
    r.report(ResultKey::ProblemSizes, std::vector<size_t>{1, 2, 3});
    r.report(ResultKey::ProblemSizes, std::vector<std::vector<size_t>>{{1, 2, 3}});
    r.preProblem(nullptr);
    r.preSolution(nullptr);
    EXPECT_DOUBLE_EQ(r.getClockMhz(), 2100.0);

    r.postSolution();
    EXPECT_TRUE(std::isnan(r.getClockMhz()));
    EXPECT_TRUE(std::isnan(r.getMemClockMhz()));
    EXPECT_TRUE(std::isnan(r.getMemBandwidthMBps()));

    r.setPerfModel(0.1, 0.2, 0.3, 0.4);
    EXPECT_DOUBLE_EQ(r.getL2ReadHits(), 0.1);
    EXPECT_DOUBLE_EQ(r.getReadEff(), 0.4);
    r.setClockMhz(1000.0);
    EXPECT_DOUBLE_EQ(perf.clock, 1000.0);
    r.finalizeReport();
}

// ===========================================================================
// MetaRunListener
// ===========================================================================

namespace
{
    class LoggingListener : public RunListener
    {
    public:
        LoggingListener(std::string name, std::shared_ptr<std::vector<std::string>> log)
            : m_name(std::move(name))
            , m_log(std::move(log))
        {
        }

        bool   moreBenchmarkRuns = false;
        bool   moreRunsInSolution = false;
        size_t warmups = 0, syncs = 0, enqueues = 0;
        size_t setWarmups = 0, setSyncs = 0, setEnqueues = 0;
        int    err = 0;

        std::shared_ptr<ResultReporter> reporter() const
        {
            return m_reporter;
        }
        std::vector<std::shared_ptr<DeviceContext>> const* devices() const
        {
            return m_devices;
        }

        bool needMoreBenchmarkRuns() const override
        {
            return moreBenchmarkRuns;
        }
        void preBenchmarkRun() override
        {
            log("preBenchmarkRun");
        }
        void postBenchmarkRun() override
        {
            log("postBenchmarkRun");
        }
        void preProblem(ContractionProblem* const) override
        {
            log("preProblem");
        }
        void postProblem() override
        {
            log("postProblem");
        }
        void preSolution(ContractionSolution* const) override
        {
            log("preSolution");
        }
        void postSolution() override
        {
            log("postSolution");
        }
        bool needMoreRunsInSolution() const override
        {
            return moreRunsInSolution;
        }
        size_t numWarmupRuns() override
        {
            return warmups;
        }
        void setNumWarmupRuns(size_t count) override
        {
            setWarmups = count;
        }
        void preWarmup() override
        {
            log("preWarmup");
        }
        void postWarmup(TimingEvents const&, TimingEvents const&) override
        {
            log("postWarmup");
        }
        void validateWarmups(std::vector<size_t> const&,
                             TimingEvents const&,
                             TimingEvents const&) override
        {
            log("validateWarmups");
        }
        size_t numSyncs() override
        {
            return syncs;
        }
        void setNumSyncs(size_t count) override
        {
            setSyncs = count;
        }
        void preSyncs() override
        {
            log("preSyncs");
        }
        void postSyncs() override
        {
            log("postSyncs");
        }
        size_t numEnqueuesPerSync() override
        {
            return enqueues;
        }
        void setNumEnqueuesPerSync(size_t count) override
        {
            setEnqueues = count;
        }
        void preEnqueues() override
        {
            log("preEnqueues");
        }
        void postEnqueues(TimingEvents const&, TimingEvents const&) override
        {
            log("postEnqueues");
        }
        void validateEnqueues(std::vector<size_t> const&,
                              TimingEvents const&,
                              TimingEvents const&) override
        {
            log("validateEnqueues");
        }
        void finalizeReport() override
        {
            log("finalizeReport");
        }
        int error() const override
        {
            return err;
        }

    private:
        void log(char const* what)
        {
            m_log->push_back(m_name + "." + what);
        }
        std::string                               m_name;
        std::shared_ptr<std::vector<std::string>> m_log;
    };

    struct MetaFixture
    {
        std::shared_ptr<std::vector<std::string>> log = std::make_shared<std::vector<std::string>>();
        std::shared_ptr<LoggingListener> a
            = std::make_shared<LoggingListener>("a", log);
        std::shared_ptr<LoggingListener> b
            = std::make_shared<LoggingListener>("b", log);
        std::shared_ptr<RecordingReporter> reporter
            = std::make_shared<RecordingReporter>();
        MetaRunListener meta;

        MetaFixture()
        {
            meta.addListener(a);
            meta.setReporter(reporter);
            meta.addListener(b);
        }
    };
}

TEST(MetaRunListenerForwarding, ForwardsReporterAndDevices)
{
    MetaFixture f;
    EXPECT_EQ(f.a->reporter(), f.reporter);
    EXPECT_EQ(f.b->reporter(), f.reporter);
    EXPECT_THROW(f.meta.setReporter(f.reporter), std::runtime_error);

    std::vector<std::shared_ptr<DeviceContext>> devices;
    f.meta.setDevices(&devices);
    EXPECT_EQ(f.a->devices(), &devices);
    EXPECT_EQ(f.b->devices(), &devices);

    // Listeners added later get the devices too.
    auto c = std::make_shared<LoggingListener>("c", f.log);
    f.meta.addListener(c);
    EXPECT_EQ(c->devices(), &devices);
    EXPECT_EQ(c->reporter(), f.reporter);
}

TEST(MetaRunListenerForwarding, ListenersAndReporterAreFixedOnceBenchmarkingBegins)
{
    MetaFixture f;
    auto        prob = makeGemm(8, 8, 8);
    // Before the first problem, listeners can still be added.
    f.meta.addListener(std::make_shared<LoggingListener>("early", f.log));
    f.meta.preProblem(&prob);
    EXPECT_THROW(f.meta.addListener(std::make_shared<LoggingListener>("late", f.log)),
                 std::runtime_error);
    MetaRunListener fresh;
    fresh.preProblem(&prob);
    EXPECT_THROW(fresh.setReporter(f.reporter), std::runtime_error);
}

TEST(MetaRunListenerForwarding, PreCallbacksRunInOrderAndPostCallbacksInReverse)
{
    MetaFixture f;
    using Calls = std::vector<std::string>;
    // The calls made since the last time this was asked.
    auto calls = [&f]() {
        Calls out = *f.log;
        f.log->clear();
        return out;
    };

    auto                prob = makeGemm(8, 8, 8);
    TimingEvents        events({}, 0, 0);
    std::vector<size_t> slots;

    f.meta.preBenchmarkRun();
    EXPECT_EQ(calls(), (Calls{"a.preBenchmarkRun", "b.preBenchmarkRun"}));
    f.meta.preProblem(&prob);
    EXPECT_EQ(calls(), (Calls{"a.preProblem", "b.preProblem"}));
    f.meta.preSolution(nullptr);
    EXPECT_EQ(calls(), (Calls{"a.preSolution", "b.preSolution"}));
    f.meta.preWarmup();
    EXPECT_EQ(calls(), (Calls{"a.preWarmup", "b.preWarmup"}));
    f.meta.postWarmup(events, events);
    EXPECT_EQ(calls(), (Calls{"b.postWarmup", "a.postWarmup"}));
    f.meta.validateWarmups(slots, events, events);
    EXPECT_EQ(calls(), (Calls{"a.validateWarmups", "b.validateWarmups"}));
    f.meta.preSyncs();
    EXPECT_EQ(calls(), (Calls{"a.preSyncs", "b.preSyncs"}));
    f.meta.preEnqueues();
    EXPECT_EQ(calls(), (Calls{"a.preEnqueues", "b.preEnqueues"}));
    f.meta.postEnqueues(events, events);
    EXPECT_EQ(calls(), (Calls{"b.postEnqueues", "a.postEnqueues"}));
    f.meta.validateEnqueues(slots, events, events);
    EXPECT_EQ(calls(), (Calls{"a.validateEnqueues", "b.validateEnqueues"}));
    f.meta.postSyncs();
    EXPECT_EQ(calls(), (Calls{"b.postSyncs", "a.postSyncs"}));
    f.meta.postSolution();
    EXPECT_EQ(calls(), (Calls{"b.postSolution", "a.postSolution"}));
    f.meta.postProblem();
    EXPECT_EQ(calls(), (Calls{"b.postProblem", "a.postProblem"}));
    f.meta.postBenchmarkRun();
    EXPECT_EQ(calls(), (Calls{"b.postBenchmarkRun", "a.postBenchmarkRun"}));
    f.meta.finalizeReport();
    EXPECT_EQ(calls(), (Calls{"a.finalizeReport", "b.finalizeReport"}));
}

TEST(MetaRunListenerForwarding, AggregatesCountsMoreRunsAndErrors)
{
    MetaFixture f;

    // The largest request wins and is handed back to every listener.
    f.a->warmups = 2;
    f.b->warmups = 5;
    EXPECT_EQ(f.meta.numWarmupRuns(), 5u);
    EXPECT_EQ(f.a->setWarmups, 5u);
    EXPECT_EQ(f.b->setWarmups, 5u);

    f.a->syncs = 7;
    f.b->syncs = 3;
    EXPECT_EQ(f.meta.numSyncs(), 7u);
    EXPECT_EQ(f.a->setSyncs, 7u);
    EXPECT_EQ(f.b->setSyncs, 7u);

    f.a->enqueues = 4;
    f.b->enqueues = 9;
    EXPECT_EQ(f.meta.numEnqueuesPerSync(), 9u);
    EXPECT_EQ(f.a->setEnqueues, 9u);
    EXPECT_EQ(f.b->setEnqueues, 9u);

    // More runs are needed as soon as any listener asks for them.
    EXPECT_FALSE(f.meta.needMoreBenchmarkRuns());
    f.b->moreBenchmarkRuns = true;
    EXPECT_TRUE(f.meta.needMoreBenchmarkRuns());

    EXPECT_FALSE(f.meta.needMoreRunsInSolution());
    f.a->moreRunsInSolution = true;
    EXPECT_TRUE(f.meta.needMoreRunsInSolution());

    // The first listener with an error decides the code.
    EXPECT_EQ(f.meta.error(), 0);
    f.b->err = 7;
    EXPECT_EQ(f.meta.error(), 7);
    f.a->err = 3;
    EXPECT_EQ(f.meta.error(), 3);
}

// ===========================================================================
// ProgramOptions
// ===========================================================================

namespace
{
    po::options_description makeDesc()
    {
        po::options_description desc("test");
        // clang-format off
        desc.add_options()
            ("help,h", "Show help")
            ("verbose,v", po::value<bool>()->default_value(false)->implicit_value(true), "Verbose")
            ("strict", po::value<bool>(), "Strict flag without implicit value")
            ("size,s", po::value<int>()->default_value(7), "Size")
            ("name", po::value<std::string>(), "Name")
            ("ratio", po::value<double>()->default_value(1.5, "1.5"), "Ratio")
            ("list", po::value<std::vector<int>>(), "Int list")
            ("files", po::value<std::vector<std::string>>(), "File list")
            ("bools", po::value<std::vector<bool>>(), "Bool list")
            ("placeholder", static_cast<po::typed_value_holder<int>*>(nullptr), "No value");
        // clang-format on
        return desc;
    }

    po::variables_map parse(std::vector<char const*> args)
    {
        args.insert(args.begin(), "prog");
        auto desc = makeDesc();
        return po::parse_command_line(static_cast<int>(args.size()), args.data(), desc);
    }
}

TEST(ProgramOptionsParsing, ParsesValuesFlagsAndMultiValues)
{
    auto vm = parse({"--size",
                     "3",
                     "--list",
                     "1,2",
                     "--list",
                     "3",
                     "-v",
                     "false",
                     "--name",
                     "abc",
                     "-h",
                     "--strict",
                     "--bools",
                     "true,0,yes",
                     "--files",
                     "a;b",
                     "--placeholder"});
    EXPECT_EQ(vm["size"].as<int>(), 3);
    EXPECT_EQ(vm["list"].as<std::vector<int>>(), (std::vector<int>{1, 2, 3}));
    EXPECT_FALSE(vm["verbose"].as<bool>());
    EXPECT_EQ(vm["name"].as<std::string>(), "abc");
    EXPECT_TRUE(vm["help"].as<bool>());
    EXPECT_TRUE(vm["strict"].as<bool>());
    EXPECT_EQ(vm["bools"].as<std::vector<bool>>(), (std::vector<bool>{true, false, true}));
    EXPECT_EQ(vm["files"].as<std::vector<std::string>>(), (std::vector<std::string>{"a", "b"}));
    EXPECT_DOUBLE_EQ(vm["ratio"].as<double>(), 1.5); // default
    EXPECT_EQ(vm.count("placeholder"), 0u);
}

TEST(ProgramOptionsParsing, ImplicitValueAndDefaults)
{
    auto vm = parse({"--verbose", "--size", "4"});
    EXPECT_TRUE(vm["verbose"].as<bool>());
    EXPECT_EQ(vm["size"].as<int>(), 4);

    auto last = parse({"--verbose"});
    EXPECT_TRUE(last["verbose"].as<bool>());
    EXPECT_EQ(last["size"].as<int>(), 7);
    // No default and not given: absent.
    EXPECT_EQ(last.count("name"), 0u);
    EXPECT_EQ(last.count("list"), 0u);
    // help is never defaulted.
    EXPECT_EQ(last.count("help"), 0u);

    auto none = parse({});
    ASSERT_EQ(none.count("verbose"), 1u); // present, holding its default
    EXPECT_FALSE(none["verbose"].as<bool>());
}

TEST(ProgramOptionsParsing, RejectsUnknownOptionsAndMissingValues)
{
    EXPECT_THROW(parse({"--nope"}), std::invalid_argument);
    EXPECT_THROW(parse({"--size"}), std::invalid_argument);
    EXPECT_THROW(parse({"--size", "abc"}), std::runtime_error);
    EXPECT_THROW(parse({"-v", "maybe"}), std::runtime_error);

    // A value that is not one of the option type's names is rejected too.
    po::options_description desc("log");
    desc.add_options()("log-level", po::value<LogLevel>()->default_value(LogLevel::Debug), "Level");
    char const* known[] = {"prog", "--log-level", "Terse"};
    auto        parsed  = po::parse_command_line(3, known, desc);
    EXPECT_EQ(parsed["log-level"].as<LogLevel>(), LogLevel::Terse);
    char const* unknown[] = {"prog", "--log-level", "Loud"};
    EXPECT_THROW(po::parse_command_line(3, unknown, desc), std::runtime_error);
}

TEST(ProgramOptionsParsing, ParsesConfigFile)
{
    std::istringstream cfg("# comment line\n"
                           "\n"
                           "   size = 9   # trailing comment\n"
                           "no equals sign here\n"
                           " = 5\n"
                           "unknown = 3\n"
                           "placeholder = 1\n"
                           "list = 4,5\n"
                           "list = 6\n"
                           "files = a,b\n"
                           "files = c\n"
                           "files =\n"
                           "v = yes\n"
                           "name = hello world\n");
    auto               desc = makeDesc();
    auto               vm   = po::parse_config_file(cfg, desc);
    EXPECT_EQ(vm["size"].as<int>(), 9);
    EXPECT_EQ(vm["list"].as<std::vector<int>>(), (std::vector<int>{4, 5, 6}));
    // Each config line is one value: no splitting on commas.
    EXPECT_EQ(vm["files"].as<std::vector<std::string>>(),
              (std::vector<std::string>{"a,b", "c"}));
    EXPECT_TRUE(vm["verbose"].as<bool>());
    // A string value is the whole rest of the line, spaces included.
    EXPECT_EQ(vm["name"].as<std::string>(), "hello world");
    EXPECT_EQ(vm.count("unknown"), 0u);
    EXPECT_EQ(vm.count("placeholder"), 0u);
    // Config files do not fill in defaults.
    EXPECT_EQ(vm.count("ratio"), 0u);

    // Current behaviour: storing a config file over the command-line values replaces
    // them, so a config value takes precedence over the command line.
    auto cli = parse({"--size", "1", "--name", "two words"});
    EXPECT_EQ(cli["name"].as<std::string>(), "two words");
    po::store(vm, cli);
    po::notify(cli);
    EXPECT_EQ(cli["size"].as<int>(), 9);
}
