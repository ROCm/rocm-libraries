// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>

#include <argparse.hpp>

#include "model-runner/CaseKey.hpp"
#include "model-runner/Coverage.hpp"
#include "model-runner/Generator.hpp"
#include "model-runner/Model.hpp"
#include "model-runner/ModelLoader.hpp"
#include "model-runner/Positions.hpp"
#include "model-runner/bench/PeakMemory.hpp"
#include "model-runner/bench/PocModelReader.hpp"
#include "model-runner/detail/CaseBuilder.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

namespace
{

constexpr int EXIT_USAGE = 2;

const auto PROGRAM_START = std::chrono::steady_clock::now();

struct Options
{
    std::string op;
    std::string tier;
    bool increment = false;
    bool list = false;
    std::string listFile;
    mr::Selection selection;
    std::string generator;
    std::string pocModel;
    std::string pocRules;
    std::set<std::uint64_t> checkpoints;
};

std::set<std::uint64_t> parseCheckpoints(const std::string& text)
{
    std::set<std::uint64_t> out;
    std::stringstream stream(text);
    std::string item;
    while(std::getline(stream, item, ','))
    {
        std::size_t used = 0;
        const unsigned long long value = std::stoull(item, &used);
        if(used != item.size())
        {
            throw std::invalid_argument("bad checkpoint '" + item + "'");
        }
        out.insert(value);
    }
    return out;
}

std::optional<Options> parseOptions(int argc, char** argv)
{
    argparse::ArgumentParser parser(
        "hipdnn_model_runner_tests", "", argparse::default_arguments::help);
    parser.add_argument("--op").required().help("operation model to use, for example _selftest");
    parser.add_argument("--tier").help("quick, standard, comprehensive or full");
    parser.add_argument("--increment")
        .flag()
        .help("keep only the cases that the tier below does not hold");
    parser.add_argument("--start").scan<'u', std::uint64_t>().help(
        "first position of the run sequence (0-based)");
    parser.add_argument("--count").scan<'u', std::uint64_t>().help(
        "number of positions from --start");
    parser.add_argument("--list").flag().help("print the cases (name, key, values)");
    parser.add_argument("--list-file").help("write the --list rows to this file");
    parser.add_argument("--generator")
        .help("benchmark a generator over --count cases: plan, poc or random");
    parser.add_argument("--poc-model").help("benchmark input: test-plans/sdpa-fwd/model.yaml");
    parser.add_argument("--poc-rules").help("benchmark input: test-plans/sdpa-fwd/rules.yaml");
    parser.add_argument("--checkpoints")
        .help("comma-separated case counts at which the benchmark prints an MRBENCH line");

    try
    {
        parser.parse_args(argc, argv);
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << "\n" << parser;
        return std::nullopt;
    }

    Options options;
    options.op = parser.get<std::string>("--op");
    if(parser.is_used("--tier"))
    {
        options.tier = parser.get<std::string>("--tier");
    }
    options.increment = parser.get<bool>("--increment");
    options.list = parser.get<bool>("--list");
    if(parser.is_used("--list-file"))
    {
        options.listFile = parser.get<std::string>("--list-file");
    }
    if(parser.is_used("--start"))
    {
        options.selection.start = parser.get<std::uint64_t>("--start");
    }
    if(parser.is_used("--count"))
    {
        options.selection.count = parser.get<std::uint64_t>("--count");
    }

    if(parser.is_used("--generator"))
    {
        options.generator = parser.get<std::string>("--generator");
    }
    if(parser.is_used("--poc-model"))
    {
        options.pocModel = parser.get<std::string>("--poc-model");
    }
    if(parser.is_used("--poc-rules"))
    {
        options.pocRules = parser.get<std::string>("--poc-rules");
    }
    if(parser.is_used("--checkpoints"))
    {
        try
        {
            options.checkpoints = parseCheckpoints(parser.get<std::string>("--checkpoints"));
        }
        catch(const std::exception& e)
        {
            std::cerr << "--checkpoints: " << e.what() << "\n";
            return std::nullopt;
        }
    }

    if(!options.generator.empty())
    {
        if(!options.tier.empty())
        {
            std::cerr << "--generator runs the benchmark; it does not take --tier\n";
            return std::nullopt;
        }
        if(options.generator != "plan" && options.generator != "poc"
           && options.generator != "random")
        {
            std::cerr << "--generator must be plan, poc or random\n";
            return std::nullopt;
        }
        if(!options.selection.count)
        {
            std::cerr << "--generator needs --count\n";
            return std::nullopt;
        }
        if(options.pocModel.empty() != options.pocRules.empty())
        {
            std::cerr << "give --poc-model and --poc-rules together\n";
            return std::nullopt;
        }
        return options;
    }
    if(options.tier.empty())
    {
        std::cerr << "--tier is required\n";
        return std::nullopt;
    }
    if(!options.list)
    {
        std::cerr << "--list is required: this runner has no engine to run cases\n";
        return std::nullopt;
    }
    return options;
}

double secondsSinceStart()
{
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - PROGRAM_START).count();
}

int runBenchmark(const Options& options)
{
    const mr::Model model = options.pocModel.empty()
                                ? mr::loadModel(mr::modelDirectory(options.op))
                                : mr::bench::readPocModel(options.pocModel, options.pocRules);
    const mr::Case base = model.baseCase();
    const mr::detail::CaseBuilder builder(model, base);
    const mr::PairCoverage validPairs(model, builder);

    std::unique_ptr<mr::CaseGenerator> generator;
    if(options.generator == "plan")
    {
        generator = mr::makePlanGenerator(model, validPairs);
    }
    else if(options.generator == "poc")
    {
        generator = mr::makePocGenerator(model);
    }
    else
    {
        generator = mr::makeRandomGenerator(model, model.seed);
    }
    std::fprintf(stderr,
                 "MRBENCH-SETUP gen=%s wall_s=%.3f axes=%zu rules=%zu settings=%zu "
                 "pairs_valid=%llu\n",
                 options.generator.c_str(),
                 secondsSinceStart(),
                 model.axes.size(),
                 model.rules.size(),
                 model.settingAxes.size(),
                 static_cast<unsigned long long>(validPairs.validCount()));

    std::ofstream listFile;
    if(!options.listFile.empty())
    {
        listFile.open(options.listFile, std::ios::binary | std::ios::trunc);
        if(!listFile)
        {
            std::cerr << "cannot write " << options.listFile << "\n";
            return EXIT_FAILURE;
        }
    }
    std::ostream& listOut = options.listFile.empty() ? std::cout : listFile;

    mr::PairCoverage coverage = validPairs;
    std::uint64_t within3 = 0;
    mr::Case c;
    const std::uint64_t count = *options.selection.count;
    std::uint64_t n = 0;
    std::string lastPhase;
    auto report = [&](const char* extra) {
        std::fprintf(stderr,
                     "MRBENCH gen=%s n=%llu wall_s=%.3f pairs_covered=%llu pairs_total=%llu "
                     "within3_share=%.4f vmhwm_kb=%llu%s\n",
                     options.generator.c_str(),
                     static_cast<unsigned long long>(n),
                     secondsSinceStart(),
                     static_cast<unsigned long long>(coverage.coveredCount()),
                     static_cast<unsigned long long>(coverage.validCount()),
                     n == 0 ? 0.0 : static_cast<double>(within3) / static_cast<double>(n),
                     static_cast<unsigned long long>(mr::bench::peakResidentKb()),
                     extra);
    };
    while(n < count)
    {
        if(!generator->next(c))
        {
            report(" end=generator_exhausted");
            break;
        }
        ++n;
        if(lastPhase != generator->phase())
        {
            lastPhase = generator->phase();
            std::fprintf(stderr,
                         "MRBENCH-PHASE gen=%s phase=%s first_n=%llu wall_s=%.3f\n",
                         options.generator.c_str(),
                         lastPhase.c_str(),
                         static_cast<unsigned long long>(n),
                         secondsSinceStart());
        }
        coverage.add(c);
        if(mr::settingChanges(model, c, base) <= 3)
        {
            ++within3;
        }
        if(options.list)
        {
            const std::uint64_t key = mr::caseKeyOf(model, c);
            listOut << mr::caseName(model, c, key) << ' ' << mr::toHex16(key) << ' '
                    << mr::caseValues(model, c) << '\n';
        }
        if(options.checkpoints.count(n) != 0)
        {
            report("");
        }
    }
    listOut.flush();
    if(!listOut)
    {
        std::cerr << "write error on the case list\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

int run(const Options& options)
{
    if(!options.generator.empty())
    {
        return runBenchmark(options);
    }
    const mr::Model model = mr::loadModel(mr::modelDirectory(options.op));
    const mr::PositionRange range
        = mr::tierRange(model.tierCounts, options.tier, options.increment);
    mr::Selection selection = options.selection;
    selection.shard = mr::shardFromEnvironment();

    std::ofstream listFile;
    if(!options.listFile.empty())
    {
        listFile.open(options.listFile, std::ios::binary | std::ios::trunc);
        if(!listFile)
        {
            std::cerr << "cannot write " << options.listFile << "\n";
            return EXIT_FAILURE;
        }
    }
    std::ostream& listOut = options.listFile.empty() ? std::cout : listFile;

    mr::EnumerationGenerator generator(model);
    mr::Case c;
    for(std::uint64_t p = 0; p < range.end; ++p)
    {
        if(!generator.next(c))
        {
            std::cerr << "the model has " << p << " cases; tier " << options.tier << " needs "
                      << range.end << "\n";
            return EXIT_FAILURE;
        }
        if(p < range.begin)
        {
            continue;
        }
        const std::uint64_t j = p - range.begin;
        if(selection.pastEnd(j))
        {
            break;
        }
        if(!selection.selects(j))
        {
            continue;
        }
        const std::uint64_t key = mr::caseKeyOf(model, c);
        listOut << mr::caseName(model, c, key) << ' ' << mr::toHex16(key) << ' '
                << mr::caseValues(model, c) << '\n';
    }
    listOut.flush();
    if(!listOut)
    {
        std::cerr << "write error on the case list\n";
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}

} // namespace

int main(int argc, char** argv)
{
    const std::optional<Options> options = parseOptions(argc, argv);
    if(!options)
    {
        return EXIT_USAGE;
    }
    try
    {
        return run(*options);
    }
    catch(const std::exception& e)
    {
        std::cerr << "hipdnn_model_runner_tests: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
