// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <argparse.hpp>
#include <hip/hip_runtime.h>
#include <hipdnn_data_sdk/utilities/PlatformUtils.hpp>

#ifndef _WIN32
#include <unistd.h>
#endif

#include "common/PlatformUtils.hpp"
#include "model-runner/CaseExecutor.hpp"
#include "model-runner/CaseKey.hpp"
#include "model-runner/Coverage.hpp"
#include "model-runner/DumpManifest.hpp"
#include "model-runner/EngineConfig.hpp"
#include "model-runner/Envelope.hpp"
#include "model-runner/Fuzz.hpp"
#include "model-runner/Gaps.hpp"
#include "model-runner/Generator.hpp"
#include "model-runner/Ledger.hpp"
#include "model-runner/Model.hpp"
#include "model-runner/ModelLoader.hpp"
#include "model-runner/Positions.hpp"
#include "model-runner/RunRecord.hpp"
#include "model-runner/Tiers.hpp"
#include "model-runner/Verdict.hpp"
#include "model-runner/bench/PeakMemory.hpp"
#include "model-runner/detail/CaseBuilder.hpp"
#include "model-runner/detail/Yaml.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

namespace
{

constexpr int EXIT_USAGE = 2;
// CTest SKIP_RETURN_CODE of the runner tests.
constexpr int EXIT_SKIP = 77;
// The tensor dump could not be written; the run stops at the case that it failed on.
constexpr int EXIT_DUMP_FAILURE = 3;

const auto PROGRAM_START = std::chrono::steady_clock::now();

enum class CaseKind
{
    Generated,
    Pins,
    ModelReferenceGaps,
};

struct Options
{
    std::string op;
    std::string tier;
    bool increment = false;
    bool list = false;
    std::string listFile;
    mr::Selection selection;
    std::string generator;
    mr::ShapesMode shapes = mr::ShapesMode::All;
    // Largest number of changes in a listed settings_stepwise_near_base case.
    int maxChanges = 3;
    std::set<std::uint64_t> checkpoints;
    mr::ExecutorOptions executor;
    std::string reportDir;
    // Writes the ledger delta and the pin-engine proposal file under --report-dir.
    bool ledgerDelta = false;
    bool fuzz = false;
    std::uint64_t seed = 0;
    // The --seed of a tier run.
    std::optional<std::uint64_t> tierSeed;
    std::string statePath;
    bool resume = false;
    mr::ShardSpec split;
    // ranking or plan for a probe run; empty otherwise.
    std::string probeName;
    // Generate only cases inside the envelope of the engine for the device's GPU.
    bool narrow = false;
    // The kind of cases of the run; empty only for --fuzz.
    std::optional<CaseKind> cases;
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

// Converts the value of the unsigned option `name` where the run uses it, so that a refusal of
// the combination comes before a bad number. The messages are those of argparse's own scan.
std::optional<std::uint64_t> parseUnsigned(const argparse::ArgumentParser& parser, const char* name)
{
    try
    {
        return argparse::details::parse_number<std::uint64_t, argparse::details::radix_10>{}(
            parser.get<std::string>(name));
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << "\n" << parser;
        return std::nullopt;
    }
}

// True when the arguments name --positions. Then --start and --count are read as text and
// converted where they are used, so that the refusal of --positions with them comes before a bad
// number; without --positions they keep argparse's own conversion and its error order.
bool namesPositions(int argc, char** argv)
{
    for(int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        if(arg == "--positions" || arg.rfind("--positions=", 0) == 0)
        {
            return true;
        }
    }
    return false;
}

// True when `argument` is an option that `parser` registers, alone or as --name=value (argparse
// splits a long argument at its first '=' when the name before it is registered), so that it is
// not list text.
bool isOptionOf(const argparse::ArgumentParser& parser, std::string_view argument)
{
    if(argument.empty())
    {
        return false;
    }
    const std::string_view name
        = argument.rfind("--", 0) == 0 ? argument.substr(0, argument.find('=')) : argument;
    try
    {
        static_cast<void>(parser[name]);
        return true;
    }
    catch(const std::logic_error&)
    {
        return false;
    }
}

// The list text given to the first --positions when it starts with '-', after argparse failed on
// it. Such a text is read as an option, so argparse reports a missing operand. An operand that
// is an option of this parser (--positions --tier quick) is not list text; an attached value
// (--positions=-5,7) always is.
std::optional<std::string>
    positionsTextWithDash(const argparse::ArgumentParser& parser, int argc, char** argv)
{
    for(int i = 1; i < argc; ++i)
    {
        const std::string_view arg = argv[i];
        std::string_view operand;
        if(arg.rfind("--positions=", 0) == 0)
        {
            operand = arg.substr(std::string_view("--positions=").size());
        }
        else if(arg == "--positions" && i + 1 < argc)
        {
            operand = argv[i + 1];
            if(isOptionOf(parser, operand))
            {
                return std::nullopt;
            }
        }
        else
        {
            continue;
        }
        if(operand.rfind('-', 0) == 0)
        {
            return std::string(operand);
        }
        return std::nullopt;
    }
    return std::nullopt;
}

std::optional<Options> parseOptions(int argc, char** argv)
{
    const bool listNamed = namesPositions(argc, argv);
    argparse::ArgumentParser parser(
        "hipdnn_model_runner_tests", "", argparse::default_arguments::help);
    parser.add_argument("--op").required().help("operation model to use, for example _selftest");
    parser.add_argument("--tier").help("quick, standard, comprehensive or full");
    parser.add_argument("--cases").help(
        "the kind of cases to run: generated, pins or model-reference-gaps");
    parser.add_argument("--fuzz").flag().help("run fuzz cases: case i comes from (model, seed, i)");
    parser.add_argument("--seed").help(
        "fuzz seed; with --tier and --generator settings_stepwise_near_base or shapes_at_base, "
        "the seed of the generator (default: the model's seed)");
    parser.add_argument("--data-mode")
        .default_value(std::string("normal"))
        .help("fuzz input data: normal or nan-inf");
    parser.add_argument("--nan-inf-one-element")
        .flag()
        .help("with --data-mode nan-inf, also write one NaN or infinity to each one-element input");
    parser.add_argument("--state").help(
        "fuzz progress file (default mr-fuzz-<op>-<engine>-<data mode>-s<seed>-<k>of<n>.state in "
        "the current directory)");
    parser.add_argument("--resume")
        .flag()
        .help("continue the fuzz run of the --state file at its next position");
    parser.add_argument("--split").help("fuzz part k/n: run position i only when i mod n = k");
    parser.add_argument("--increment")
        .flag()
        .help("keep only the cases that the tier below does not hold");
    argparse::Argument& startOption = parser.add_argument("--start");
    argparse::Argument& countOption = parser.add_argument("--count");
    if(!listNamed)
    {
        startOption.scan<'u', std::uint64_t>();
        countOption.scan<'u', std::uint64_t>();
    }
    startOption.help(
        "first position of the run, counted in the cases of the --cases kind (0-based)");
    countOption.help("number of positions from --start");
    parser.add_argument("--positions")
        .help("with --cases generated and --tier: run only these positions, as a comma-separated "
              "list of positions and ranges a-b in ascending order, for example 3,7-9,42; not "
              "with --start or --count");
    parser.add_argument("--list").flag().help("print the cases (name, key, values)");
    parser.add_argument("--list-file").help("write the --list rows to this file");
    parser.add_argument("--generator")
        .help("with --cases generated: settings_stepwise_near_base (default), shapes_at_base or "
              "random; without --tier it runs the benchmark");
    parser.add_argument("--shapes")
        .help("with --cases generated and --tier: all (default) keeps every case; real keeps only "
              "the real-model cases (shape group cases of shapes_at_base; the other generators "
              "give no case); synthetic drops them");
    parser.add_argument("--max-changes")
        .scan<'i', int>()
        .help("with settings_stepwise_near_base: most changes in a listed case, 3 or 4 (default "
              "3)");
    parser.add_argument("--checkpoints")
        .help("comma-separated case counts at which the benchmark prints an MRBENCH line");
    parser.add_argument("--engine").help("engine under test, or GPU_REF for the GPU reference");
    parser.add_argument("--test-article").help("plugin library that holds the engine");
    parser.add_argument("--test-config").help("engine TOML file");
    parser.add_argument("--oracle").default_value(std::string("gpu")).help("gpu or cpu");
    parser.add_argument("--cpu-oracle-max-elements")
        .scan<'u', std::uint64_t>()
        .help("with --oracle cpu, cases with more tensor elements are not checked");
    parser.add_argument("--data-seed")
        .scan<'u', std::uint64_t>()
        .help("seed of the input data (default 0)");
    parser.add_argument("--no-validate").flag().help("do not call validate() after from_binary()");
    parser.add_argument("--probe").help(
        "ranking or plan: stop after engine selection or plan build; no data, no oracle");
    parser.add_argument("--narrow")
        .flag()
        .help("generate only cases inside the --engine envelope for the GPU of the device");
    parser.add_argument("--report-dir")
        .help("directory for records.jsonl (records.<k>of<N>.jsonl when the run is sharded); with "
              "--ledger-delta, also ledger-delta.json and pin-engine-proposals.json, named "
              "the same way; with shapes_at_base, shapes-never-fit.txt, which keeps a fixed "
              "name, so give each shard its own directory");
    parser.add_argument("--ledger-delta")
        .flag()
        .help("write ledger-delta.json and pin-engine-proposals.json under --report-dir; a "
              "sharded run names them like records.<k>of<N>.jsonl");

    try
    {
        parser.parse_args(argc, argv);
    }
    catch(const std::exception& e)
    {
        if(std::string_view(e.what()) == "Too few arguments for '--positions'.")
        {
            if(const auto list = positionsTextWithDash(parser, argc, argv))
            {
                try
                {
                    mr::selectionOfPositions(*list);
                }
                catch(const std::exception& listError)
                {
                    std::cerr << "--positions: " << listError.what() << "\n";
                    return std::nullopt;
                }
            }
        }
        std::cerr << e.what() << "\n" << parser;
        return std::nullopt;
    }

    Options options;
    options.op = parser.get<std::string>("--op");
    if(parser.is_used("--tier"))
    {
        options.tier = parser.get<std::string>("--tier");
    }
    options.fuzz = parser.get<bool>("--fuzz");
    options.narrow = parser.get<bool>("--narrow");
    if(parser.is_used("--cases"))
    {
        const std::string cases = parser.get<std::string>("--cases");
        if(cases == "generated")
        {
            options.cases = CaseKind::Generated;
        }
        else if(cases == "pins")
        {
            options.cases = CaseKind::Pins;
        }
        else if(cases == "model-reference-gaps")
        {
            options.cases = CaseKind::ModelReferenceGaps;
        }
        else
        {
            std::cerr << "--cases must be generated, pins or model-reference-gaps\n";
            return std::nullopt;
        }
    }
    if(options.fuzz)
    {
        if(options.cases)
        {
            std::cerr << "--fuzz does not take --cases\n";
            return std::nullopt;
        }
        if(parser.is_used("--positions"))
        {
            std::cerr << "--fuzz does not take --positions\n";
            return std::nullopt;
        }
    }
    else if(!options.cases)
    {
        std::cerr << "--cases is required: generated, pins or model-reference-gaps\n";
        return std::nullopt;
    }
    else
    {
        if(*options.cases != CaseKind::Generated)
        {
            const bool gaps = *options.cases == CaseKind::ModelReferenceGaps;
            const char* const kind = gaps ? "model-reference-gaps" : "pins";
            if(gaps && parser.is_used("--tier"))
            {
                std::cerr << "--tier does not apply: --cases model-reference-gaps has no tier\n";
                return std::nullopt;
            }
            if(gaps && parser.get<bool>("--increment"))
            {
                std::cerr << "--increment does not apply: --cases model-reference-gaps has no "
                             "tier\n";
                return std::nullopt;
            }
            if(gaps && parser.is_used("--probe"))
            {
                std::cerr << "--probe does not apply: --cases model-reference-gaps is always a "
                             "plan-stage probe\n";
                return std::nullopt;
            }
            const std::pair<const char*, bool> generatedOnly[] = {
                {"--generator", parser.is_used("--generator")},
                {"--shapes", parser.is_used("--shapes")},
                {"--seed", !gaps && parser.is_used("--seed")},
                {"--max-changes", parser.is_used("--max-changes")},
                {"--narrow", options.narrow},
                {"--positions", parser.is_used("--positions")},
            };
            for(const auto& [name, used] : generatedOnly)
            {
                if(used)
                {
                    std::cerr << name << " applies to --cases generated; --cases " << kind
                              << " does not take it\n";
                    return std::nullopt;
                }
            }
            if(!gaps && options.tier.empty())
            {
                std::cerr << "--cases pins needs --tier\n";
                return std::nullopt;
            }
        }
        else if(options.tier.empty() && parser.is_used("--positions"))
        {
            std::cerr << "--positions needs --tier\n";
            return std::nullopt;
        }
        else if(options.tier.empty()
                && (!parser.is_used("--generator")
                    || parser.get<std::string>("--generator").empty()))
        {
            std::cerr << "give --tier, or --generator with --cases generated for the benchmark\n";
            return std::nullopt;
        }
    }
    options.increment = parser.get<bool>("--increment");
    options.list = parser.get<bool>("--list");
    if(parser.is_used("--list-file"))
    {
        options.listFile = parser.get<std::string>("--list-file");
    }
    if(parser.is_used("--positions") && (parser.is_used("--start") || parser.is_used("--count")))
    {
        std::cerr << "--positions does not take --start or --count\n";
        return std::nullopt;
    }
    if(parser.is_used("--start"))
    {
        const auto start = listNamed ? parseUnsigned(parser, "--start")
                                     : std::optional(parser.get<std::uint64_t>("--start"));
        if(!start)
        {
            return std::nullopt;
        }
        options.selection.start = *start;
    }
    if(parser.is_used("--count"))
    {
        const auto count = listNamed ? parseUnsigned(parser, "--count")
                                     : std::optional(parser.get<std::uint64_t>("--count"));
        if(!count)
        {
            return std::nullopt;
        }
        options.selection.count = *count;
    }
    if(parser.is_used("--positions"))
    {
        try
        {
            options.selection = mr::selectionOfPositions(parser.get<std::string>("--positions"));
        }
        catch(const std::exception& e)
        {
            std::cerr << "--positions: " << e.what() << "\n";
            return std::nullopt;
        }
    }

    if(parser.is_used("--generator"))
    {
        options.generator = parser.get<std::string>("--generator");
    }
    if(parser.is_used("--shapes"))
    {
        const std::string& shapes = parser.get<std::string>("--shapes");
        if(shapes == "all")
        {
            options.shapes = mr::ShapesMode::All;
        }
        else if(shapes == "real")
        {
            options.shapes = mr::ShapesMode::Real;
        }
        else if(shapes == "synthetic")
        {
            options.shapes = mr::ShapesMode::Synthetic;
        }
        else
        {
            std::cerr << "--shapes must be all, real or synthetic\n";
            return std::nullopt;
        }
    }
    if(parser.is_used("--engine"))
    {
        options.executor.engine = parser.get<std::string>("--engine");
    }
    if(parser.is_used("--test-article"))
    {
        options.executor.testArticle = parser.get<std::string>("--test-article");
    }
    if(parser.is_used("--test-config"))
    {
        options.executor.testConfig = parser.get<std::string>("--test-config");
    }
    const std::string oracle = parser.get<std::string>("--oracle");
    if(oracle != "gpu" && oracle != "cpu")
    {
        std::cerr << "--oracle must be gpu or cpu\n";
        return std::nullopt;
    }
    options.executor.oracle = oracle == "cpu" ? mr::OracleKind::Cpu : mr::OracleKind::Gpu;
    if(parser.is_used("--cpu-oracle-max-elements"))
    {
        options.executor.cpuOracleMaxElements
            = parser.get<std::uint64_t>("--cpu-oracle-max-elements");
    }
    if(parser.is_used("--data-seed"))
    {
        options.executor.dataSeed = parser.get<std::uint64_t>("--data-seed");
    }
    options.executor.validate = !parser.get<bool>("--no-validate");
    if(parser.is_used("--probe"))
    {
        const std::string probe = parser.get<std::string>("--probe");
        if(probe != "ranking" && probe != "plan")
        {
            std::cerr << "--probe must be ranking or plan\n";
            return std::nullopt;
        }
        options.executor.probe
            = probe == "ranking" ? mr::ProbeStage::Ranking : mr::ProbeStage::Plan;
        options.probeName = probe;
    }
    if(parser.is_used("--report-dir"))
    {
        options.reportDir = parser.get<std::string>("--report-dir");
    }
    options.ledgerDelta = parser.get<bool>("--ledger-delta");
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

    if(!options.generator.empty() && options.generator != mr::SETTINGS_STEPWISE_NEAR_BASE
       && options.generator != mr::SHAPES_AT_BASE && options.generator != "random")
    {
        std::cerr << "--generator must be settings_stepwise_near_base, shapes_at_base or "
                     "random\n";
        return std::nullopt;
    }
    if(parser.is_used("--max-changes"))
    {
        options.maxChanges = parser.get<int>("--max-changes");
        const bool stepwise
            = options.generator.empty() || options.generator == mr::SETTINGS_STEPWISE_NEAR_BASE;
        if(!stepwise || (options.maxChanges != 3 && options.maxChanges != 4))
        {
            std::cerr << "--max-changes needs the settings_stepwise_near_base generator and must "
                         "be 3 or 4\n";
            return std::nullopt;
        }
    }
    if(parser.is_used("--shapes") && (options.fuzz || options.tier.empty()))
    {
        std::cerr << "--shapes needs --tier and does not take --fuzz\n";
        return std::nullopt;
    }
    options.resume = parser.get<bool>("--resume");
    if(!options.probeName.empty() && (options.fuzz || options.list || options.tier.empty()))
    {
        std::cerr << "--probe needs --tier and does not take --fuzz or --list\n";
        return std::nullopt;
    }
    if(options.cases == CaseKind::ModelReferenceGaps)
    {
        options.executor.probe = mr::ProbeStage::Plan;
        options.probeName = "plan";
    }
    if(options.narrow
       && (options.fuzz || options.list || options.tier.empty() || options.executor.engine.empty()))
    {
        std::cerr << "--narrow needs --tier and --engine and does not take --fuzz or --list\n";
        return std::nullopt;
    }
    const bool tierSeed
        = parser.is_used("--seed") && !options.fuzz && !options.tier.empty()
          && (options.generator.empty() || options.generator == mr::SETTINGS_STEPWISE_NEAR_BASE
              || options.generator == mr::SHAPES_AT_BASE);
    if(tierSeed)
    {
        const auto seed = parseUnsigned(parser, "--seed");
        if(!seed)
        {
            return std::nullopt;
        }
        options.tierSeed = *seed;
    }
    const bool fuzzOnlyUsed
        = (parser.is_used("--seed") && !tierSeed) || parser.is_used("--data-mode")
          || parser.is_used("--nan-inf-one-element") || parser.is_used("--state") || options.resume
          || parser.is_used("--split");
    if(!options.fuzz)
    {
        if(fuzzOnlyUsed)
        {
            std::cerr << "--seed, --data-mode, --nan-inf-one-element, --state, --resume and "
                         "--split need --fuzz; --seed also works with --tier and --generator "
                         "settings_stepwise_near_base or shapes_at_base\n";
            return std::nullopt;
        }
    }
    else
    {
        if(!options.tier.empty() || options.increment || !options.generator.empty()
           || !options.checkpoints.empty())
        {
            std::cerr << "--fuzz does not take --tier, --increment, --generator or --checkpoints\n";
            return std::nullopt;
        }
        if(!parser.is_used("--seed"))
        {
            std::cerr << "--fuzz needs --seed\n";
            return std::nullopt;
        }
        const auto seed = parseUnsigned(parser, "--seed");
        if(!seed)
        {
            return std::nullopt;
        }
        options.seed = *seed;
        const auto mode = mr::parseDataMode(parser.get<std::string>("--data-mode"));
        if(!mode)
        {
            std::cerr << "--data-mode must be normal or nan-inf\n";
            return std::nullopt;
        }
        options.executor.dataMode = *mode;
        options.executor.nanInfOneElement = parser.get<bool>("--nan-inf-one-element");
        if(options.executor.nanInfOneElement && *mode != mr::DataMode::NanInf)
        {
            std::cerr << "--nan-inf-one-element needs --data-mode nan-inf\n";
            return std::nullopt;
        }
        if(parser.is_used("--split"))
        {
            try
            {
                options.split = mr::parseSplit(parser.get<std::string>("--split"));
            }
            catch(const std::exception& e)
            {
                std::cerr << "--split: " << e.what() << "\n";
                return std::nullopt;
            }
        }
        if(parser.is_used("--state"))
        {
            options.statePath = parser.get<std::string>("--state");
        }
        if(options.resume && (parser.is_used("--start") || parser.is_used("--count")))
        {
            std::cerr << "--resume takes the start and the end from the state file\n";
            return std::nullopt;
        }
        if(options.list)
        {
            if(options.resume || !options.selection.count)
            {
                std::cerr << "--fuzz --list needs --count and does not take --resume\n";
                return std::nullopt;
            }
        }
        else if(options.executor.engine.empty())
        {
            std::cerr << "give --list, or --engine to run the cases\n";
            return std::nullopt;
        }
        return options;
    }
    if(options.tier.empty() && *options.cases == CaseKind::Generated)
    {
        if(!options.selection.count)
        {
            std::cerr << "the benchmark needs --count\n";
            return std::nullopt;
        }
        return options;
    }
    if(options.generator.empty() && *options.cases == CaseKind::Generated)
    {
        options.generator = mr::SETTINGS_STEPWISE_NEAR_BASE;
    }
    if(!options.checkpoints.empty())
    {
        std::cerr << "--checkpoints is a benchmark option\n";
        return std::nullopt;
    }
    if(!options.list && options.executor.engine.empty())
    {
        std::cerr << "give --list, or --engine to run the cases\n";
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
    if(options.generator == mr::SHAPES_AT_BASE)
    {
        std::cerr << "the benchmark does not run the shapes_at_base generator\n";
        return EXIT_FAILURE;
    }
    const mr::Model model = mr::loadModel(mr::modelDirectory(options.op));
    const mr::Case base = model.baseCase();
    const mr::detail::CaseBuilder builder(model, base);
    const mr::PairCoverage validPairs(model, builder);

    std::unique_ptr<mr::CaseGenerator> generator;
    if(options.generator == mr::SETTINGS_STEPWISE_NEAR_BASE)
    {
        generator = mr::makeSettingsStepwiseNearBaseGenerator(
            model, base, options.maxChanges, model.seed);
    }
    else
    {
        generator = mr::makeRandomGenerator(model, model.seed);
    }
    std::fprintf(stderr,
                 "MRBENCH-SETUP gen=%s wall_s=%.3f axes=%zu rules=%zu settings=%zu "
                 "pairs_valid=%llu shape_tier_pairs_valid=%llu\n",
                 options.generator.c_str(),
                 secondsSinceStart(),
                 model.axes.size(),
                 model.rules.size(),
                 model.settingAxes.size(),
                 static_cast<unsigned long long>(validPairs.validCount()),
                 static_cast<unsigned long long>(validPairs.shapeTierValidCount()));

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
                     "shape_tier_pairs_covered=%llu shape_tier_pairs_total=%llu "
                     "within3_share=%.4f vmhwm_kb=%llu%s\n",
                     options.generator.c_str(),
                     static_cast<unsigned long long>(n),
                     secondsSinceStart(),
                     static_cast<unsigned long long>(coverage.coveredCount()),
                     static_cast<unsigned long long>(coverage.validCount()),
                     static_cast<unsigned long long>(coverage.shapeTierCoveredCount()),
                     static_cast<unsigned long long>(coverage.shapeTierValidCount()),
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

std::size_t tierIndexOf(std::string_view tier)
{
    const auto at = std::find(mr::TIER_NAMES.begin(), mr::TIER_NAMES.end(), tier);
    return static_cast<std::size_t>(at - mr::TIER_NAMES.begin());
}

// The input ranges that a pin gives itself; none for a case that is not a pin.
const mr::FillRecipes& pinFillOf(const mr::Pin* pin)
{
    static const mr::FillRecipes NONE;
    return pin != nullptr ? pin->fill : NONE;
}

void writeRow(std::ostream& out,
              const mr::Model& model,
              const mr::Case& c,
              const mr::Pin* pin,
              const std::string& gaps)
{
    const std::uint64_t key = mr::caseKeyOf(model, c, pinFillOf(pin));
    out << mr::caseName(model, c, key) << ' ' << mr::toHex16(key) << ' '
        << mr::caseValues(model, c);
    if(pin != nullptr)
    {
        out << " pin=" << pin->id;
    }
    if(!gaps.empty())
    {
        out << " gaps=" << gaps;
    }
    out << '\n';
}

// Calls `visit` for every selected position of the run, in order, with its case, its pin (null
// for a case that is not a pin) and the ids of the gaps it breaks. A run holds one kind of case:
// with --cases generated the positions are those of `generated`; with --cases pins they are the
// indices into `pinOrder`, which holds indices into `pins`; with --cases model-reference-gaps
// they are the indices into `gapCases`.
void forEachSelected(
    const Options& options,
    const mr::Model& model,
    const mr::Case& base,
    const std::vector<mr::Pin>& pins,
    const std::vector<std::size_t>& pinOrder,
    const std::vector<mr::GapCase>& gapCases,
    const mr::PositionRange& generated,
    const mr::Selection& selection,
    const std::function<void(std::uint64_t, const mr::Case&, const mr::Pin*, const std::string&)>&
        visit)
{
    if(*options.cases == CaseKind::ModelReferenceGaps)
    {
        for(std::uint64_t j = 0; j < gapCases.size() && !selection.pastEnd(j); ++j)
        {
            if(selection.selects(j))
            {
                const mr::GapCase& gapCase = gapCases[static_cast<std::size_t>(j)];
                visit(j, gapCase.values, nullptr, mr::gapIdsText(gapCase));
            }
        }
        return;
    }
    if(*options.cases == CaseKind::Pins)
    {
        for(std::uint64_t j = 0; j < pinOrder.size() && !selection.pastEnd(j); ++j)
        {
            if(selection.selects(j))
            {
                const mr::Pin& pin = pins[pinOrder[static_cast<std::size_t>(j)]];
                visit(j, pin.values, &pin, "");
            }
        }
        return;
    }
    if(selection.start < generated.end - generated.begin)
    {
        const std::unique_ptr<mr::CaseGenerator> generator = mr::makeGenerator(
            options.generator, model, base, options.maxChanges, options.tierSeed, options.shapes);
        mr::forEachGenerated(
            *generator,
            options.generator,
            model.tierCounts,
            tierIndexOf(options.tier),
            generated,
            options.reportDir,
            std::cerr,
            [&](std::uint64_t j, const mr::Case& c) {
                if(selection.pastEnd(j))
                {
                    return false;
                }
                if(selection.selects(j))
                {
                    visit(j, c, nullptr, "");
                }
                return true;
            },
            selection);
    }
}

std::string hostName()
{
#ifdef _WIN32
    return hipdnn_data_sdk::utilities::getEnv("COMPUTERNAME");
#else
    char name[256] = {};
    return gethostname(name, sizeof(name) - 1) == 0 ? std::string(name) : std::string();
#endif
}

// Runs single cases against the engine, prints their MR lines, writes their records and counts
// their verdicts.
class CaseRunner
{
public:
    CaseRunner(const Options& options,
               const mr::Model& model,
               const std::filesystem::path& dir,
               const mr::EngineConfig& config,
               std::ofstream& records,
               bool trackLedgerDelta)
        : _options(options)
        , _model(model)
        , _config(config)
        , _records(records)
        , _trackLedgerDelta(trackLedgerDelta)
        , _executor(model, config, dir, options.executor)
        , _platform(hipdnn_integration_tests::currentPlatform())
        , _ledger(mr::Ledger::load(
              dir / "ledger.support.json", options.executor.engine, _executor.gpuArch()))
    {
        const auto envelope = mr::loadEnvelope(model, dir, options.executor.engine);
        if(auto rules = mr::claimRules(envelope, gpuArch(), _platform))
        {
            _envelopeRules = std::move(*rules);
            _envelopeLimits = mr::envelopeLimits(envelope, gpuArch(), _platform);
            _envelopeFile = mr::envelopePath(dir, options.executor.engine).filename().string();
        }
    }

    // The envelope file name, or "none" when the engine has no envelope for the verdict on this
    // GPU.
    std::string envelopeName() const
    {
        return _envelopeFile.empty() ? "none" : _envelopeFile;
    }

    const std::string& gpuArch() const
    {
        return _executor.gpuArch();
    }

    mr::Ledger& ledger()
    {
        return _ledger;
    }

    // Pins that passed with this engine but were not already listed for it on this run's GPU and
    // platform, collected when ledger-delta tracking is on.
    const std::set<std::string>& proposedPins() const
    {
        return _proposedPins;
    }

    bool anyFailed() const
    {
        return _anyFailed;
    }

    void run(std::uint64_t j,
             const mr::Case& c,
             const mr::Pin* pinOfCase,
             bool pinRequiresEngine,
             const std::string& gaps)
    {
        const auto begin = std::chrono::steady_clock::now();
        const std::string pin = pinOfCase != nullptr ? pinOfCase->id : std::string();
        const mr::FillRecipes& pinFill = pinFillOf(pinOfCase);
        const std::uint64_t key = mr::caseKeyOf(_model, c, pinFill);
        mr::CaseRecord record;
        record.op = _options.op;
        record.name = mr::caseName(_model, c, key);
        record.key = mr::toHex16(key);
        record.engine = _options.executor.engine;
        record.gpu = gpuArch();
        record.position = j;
        record.pin = pin;
        record.values = mr::caseValues(_model, c);
        record.probe = _options.probeName;
        record.gaps = gaps;
        if(_records.is_open())
        {
            _records << mr::startedJsonLine(j, record.key, record.values) << "\n" << std::flush;
            if(!_records)
            {
                throw std::runtime_error("cannot write the records file");
            }
        }
        mr::VerdictContext context;
        context.gapCase = !gaps.empty();
        context.gpuReferenceEngine = _options.executor.engine == "GPU_REF";
        if(!_envelopeFile.empty())
        {
            context.envelope = mr::insideEnvelope(_envelopeRules, _envelopeLimits, _model, c)
                                   ? mr::VerdictContext::Envelope::Inside
                                   : mr::VerdictContext::Envelope::Outside;
        }
        record.envelope = mr::envelopeSideName(context.envelope);
        mr::VerdictResult verdict;
        mr::CaseOutcome outcome;
        if(const auto hit = _config.findSkip(c, gpuArch(), _platform))
        {
            verdict = mr::skippedVerdict(*hit);
            reconcileDumpForSkip(record.key);
        }
        else
        {
            outcome = _executor.run(c, key, record.name, pinFill);
            context.inLedger = _ledger.contains(record.key);
            context.pinRequiresEngine = pinRequiresEngine;
            verdict = mr::verdictOf(outcome, context);
            record.declineStage = mr::declineStageName(outcome.declineStage);
            record.validateRefused = outcome.validateRefused;
            _validateRefused += outcome.validateRefused ? 1 : 0;
            if(outcome.oracle == mr::CaseOutcome::Oracle::Unsupported)
            {
                ++_referenceUnsupported;
            }
            if(_trackLedgerDelta
               && (verdict.cause == "accepted" || verdict.cause == "unclaimed_support"))
            {
                _ledger.noteAcceptedCorrect(record.key);
            }
            else if(_trackLedgerDelta && !outcome.accepted && outcome.graphBuilt)
            {
                _ledger.noteDeclined(record.key);
            }
            if(_trackLedgerDelta
               && mr::shouldProposePinEngine(
                   pin, pinRequiresEngine, verdict.verdict, verdict.cause))
            {
                _proposedPins.insert(pin);
            }
        }
        record.verdict = verdict.verdict;
        record.cause = verdict.cause;
        record.ticket = verdict.ticket;
        record.detail = verdict.detail;
        record.wallMs
            = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin)
                  .count();
        if(!outcome.dump.root.empty())
        {
            hipdnn_integration_tests::bundle::dumpGuard(
                "manifests", [&] { mr::writeDumpManifests(outcome, record, dumpListFacts()); });
        }
        _summary.add(verdict.verdict, verdict.cause, record.envelope);
        _anyFailed = _anyFailed || verdict.fails;
        std::cout << mr::mrLine(record) << "\n" << std::flush;
        if(_records.is_open())
        {
            _records << mr::toJsonLine(record) << "\n" << std::flush;
            if(!_records)
            {
                throw std::runtime_error("cannot write the records file");
            }
        }
    }

    void printSummary() const
    {
        _summary.print(std::cout);
        std::cout << "MR-SUMMARY reference_unsupported=" << _referenceUnsupported << "\n";
        std::cout << "MR-SUMMARY validate_refused=" << _validateRefused << "\n";
    }

private:
    // Takes an engine that the case folder lists but that is no longer intact out of the listing,
    // for a case that a skip rule skips; a case folder that does not exist stays absent.
    void reconcileDumpForSkip(const std::string& keyHex) const
    {
        hipdnn_integration_tests::bundle::dumpGuard("engine preparation", [&] {
            const std::filesystem::path root = hipdnn_integration_tests::bundle::outputDumpRoot();
            if(root.empty() || _options.executor.probe != mr::ProbeStage::None)
            {
                return;
            }
            mr::prepareEnginePublication(
                root / keyHex,
                hipdnn_integration_tests::bundle::dumpEngineDir(_options.executor.engine));
        });
    }

    mr::DumpListFacts dumpListFacts() const
    {
        mr::DumpListFacts facts;
        if(!_options.cases)
        {
            facts.cases = "fuzz";
        }
        else if(*_options.cases == CaseKind::Generated)
        {
            facts.cases = "generated";
        }
        else
        {
            facts.cases = *_options.cases == CaseKind::Pins ? "pins" : "model-reference-gaps";
        }
        facts.generator = _options.generator;
        facts.maxChanges = _options.maxChanges;
        facts.tier = _options.tier;
        if(!_options.cases)
        {
            facts.listSeed = _options.seed;
        }
        else if(*_options.cases == CaseKind::Generated)
        {
            facts.listSeed = _options.generator == "random"
                                 ? _model.seed
                                 : _options.tierSeed.value_or(_model.seed);
        }
        facts.dataSeed = _options.executor.dataSeed;
        facts.oracle = _options.executor.oracle == mr::OracleKind::Gpu ? "gpu" : "cpu";
        facts.node = hostName();
        facts.nodeModel = mr::currentGpuName();
        return facts;
    }

    const Options& _options;
    const mr::Model& _model;
    const mr::EngineConfig& _config;
    std::ofstream& _records;
    // False for fuzz and probe runs. In a fuzz run the delta grows with each new key, and the run
    // can have no end.
    bool _trackLedgerDelta;
    mr::CaseExecutor _executor;
    std::string _platform;
    mr::Ledger _ledger;
    std::set<std::string> _proposedPins;
    std::vector<mr::ForbidRule> _envelopeRules;
    std::vector<mr::NumericLimit> _envelopeLimits;
    std::string _envelopeFile;
    mr::RunSummary _summary;
    std::uint64_t _validateRefused = 0;
    std::uint64_t _referenceUnsupported = 0;
    bool _anyFailed = false;
};

mr::EngineConfig loadEngineConfig(const Options& options, const mr::Model& model)
{
    if(options.executor.testConfig.empty())
    {
        return mr::EngineConfig();
    }
    return mr::EngineConfig(options.executor.testConfig, model, options.op, std::cerr);
}

int runFuzz(const Options& options)
{
    const std::filesystem::path dir = mr::modelDirectory(options.op);
    const mr::Model model = mr::loadModel(dir);
    mr::checkFingerprint(model, dir);
    const mr::ShardSpec environmentShard = mr::shardFromEnvironment();
    if(environmentShard.total != 1)
    {
        throw std::runtime_error("--fuzz takes its part from --split, not from GTEST_TOTAL_SHARDS");
    }

    mr::FuzzState state;
    state.op = options.op;
    state.seed = options.seed;
    state.fingerprint = mr::toHex16(mr::modelFingerprint(mr::fingerprintBytes(model, dir)));
    state.dataMode = options.executor.dataMode;
    state.split = options.split;
    state.engine = options.executor.engine;
    state.dataSeed = options.executor.dataSeed;
    state.oracle = options.executor.oracle == mr::OracleKind::Cpu ? "cpu" : "gpu";
    state.nanInfOneElement = options.executor.nanInfOneElement;
    const std::filesystem::path statePath
        = options.statePath.empty()
              ? mr::defaultFuzzStatePath(
                    options.op, state.engine, state.dataMode, options.seed, options.split)
              : std::filesystem::path(options.statePath);
    if(options.resume)
    {
        const mr::FuzzState saved = mr::loadFuzzState(statePath);
        const std::string conflict = mr::fuzzStateConflict(saved, state);
        if(!conflict.empty())
        {
            std::cerr << "--resume refused for " << statePath.string() << ": " << conflict << "\n";
            return EXIT_FAILURE;
        }
        state.start = saved.start;
        state.end = saved.end;
        state.lastFinished = saved.lastFinished;
    }
    else
    {
        state.start = options.selection.start;
        if(options.selection.count)
        {
            state.end = state.start + *options.selection.count;
        }
    }
    mr::Selection selection;
    selection.start = state.resumePosition();
    if(state.end)
    {
        selection.count = *state.end > selection.start ? *state.end - selection.start : 0;
    }
    selection.shard = state.split;
    const mr::FuzzSampler sampler(model);
    mr::Case c;

    if(options.list)
    {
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
        for(std::uint64_t i = selection.start; !selection.pastEnd(i); ++i)
        {
            if(selection.selects(i))
            {
                sampler.caseAt(state.seed, i, c);
                listOut << "i=" << i << ' ';
                writeRow(listOut, model, c, nullptr, "");
            }
        }
        listOut.flush();
        return listOut ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    const mr::EngineConfig config = loadEngineConfig(options, model);
    if(options.resume && !options.reportDir.empty())
    {
        const std::size_t dropped = mr::trimFuzzRecords(std::filesystem::path(options.reportDir)
                                                            / mr::recordsFileName(state.split),
                                                        state.lastFinished);
        std::cout << "MR-FUZZ-TRIM dropped=" << dropped << "\n";
    }
    if(!options.resume)
    {
        mr::saveFuzzState(state, statePath);
    }
    std::ofstream records = mr::openRecords(options.reportDir, state.split, options.resume);
    CaseRunner runner(options, model, dir, config, records, false);
    const std::vector<std::pair<std::string, std::string>> header
        = {{"fuzz_header", "1"},
           {"op", state.op},
           {"seed", std::to_string(state.seed)},
           {"fingerprint", state.fingerprint},
           {"data_mode", mr::dataModeName(state.dataMode)},
           {"split", mr::splitText(state.split)},
           {"start", std::to_string(selection.start)},
           {"end", state.end ? std::to_string(*state.end) : "none"},
           {"engine", state.engine},
           {"data_seed", std::to_string(state.dataSeed)},
           {"oracle", state.oracle},
           {"nan_inf_one_element", state.nanInfOneElement ? "1" : "0"},
           {"gpu", runner.gpuArch()}};
    std::cout << "MR-FUZZ";
    for(const auto& [name, value] : header)
    {
        if(name != "fuzz_header")
        {
            std::cout << ' ' << name << '=' << value;
        }
    }
    std::cout << "\nMR-FUZZ-STATE path=" << std::filesystem::absolute(statePath).string()
              << (options.resume ? " resumed" : "") << "\n"
              << std::flush;
    if(records.is_open())
    {
        records << mr::jsonObjectLine(header) << "\n" << std::flush;
        if(!records)
        {
            throw std::runtime_error("cannot write the records file");
        }
    }
    for(std::uint64_t i = selection.start; !selection.pastEnd(i); ++i)
    {
        if(!selection.selects(i))
        {
            continue;
        }
        sampler.caseAt(state.seed, i, c);
        runner.run(i, c, nullptr, false, "");
        state.lastFinished = i;
        mr::saveFuzzState(state, statePath);
    }
    runner.printSummary();
    return runner.anyFailed() ? EXIT_FAILURE : EXIT_SUCCESS;
}

// The model with the rules of the engine's envelope for the device's GPU and platform added.
// Throws std::runtime_error when there is no envelope for the GPU and platform or the base is
// outside it.
mr::Model narrowedModel(const Options& options,
                        const mr::Model& model,
                        const std::filesystem::path& dir,
                        const mr::Case& base)
{
    const std::string gpu = mr::currentGpuArch();
    const std::string platform = hipdnn_integration_tests::currentPlatform();
    const std::string& engine = options.executor.engine;
    const auto envelope = mr::loadEnvelope(model, dir, engine);
    const auto found = mr::envelopeRules(envelope, gpu, platform);
    if(!found)
    {
        throw std::runtime_error("--narrow: no envelope for " + engine + " on " + gpu + " ("
                                 + mr::envelopePath(dir, engine).string() + ")");
    }
    const std::vector<mr::ForbidRule>& rules = *found;
    const std::vector<mr::NumericLimit> limits = mr::envelopeLimits(envelope, gpu, platform);
    mr::Model narrowed;
    try
    {
        narrowed = mr::narrowModel(model, rules, base, limits);
    }
    catch(const std::runtime_error& e)
    {
        throw std::runtime_error("--narrow: " + engine + " on " + gpu + ": " + e.what());
    }
    std::cout << "MR-NARROW gpu=" << gpu << " rules=" << rules.size() << " limits=" << limits.size()
              << "\n";
    return narrowed;
}

// The run-time start of `tier`. The generator's stderr lines are dropped, because the run that
// follows prints them again.
std::uint64_t silentTierStart(const Options& options,
                              const mr::Model& model,
                              const mr::Case& base,
                              std::size_t tier)
{
    struct Silence
    {
        std::ostringstream sink;
        std::streambuf* saved = std::cerr.rdbuf(sink.rdbuf());
        ~Silence()
        {
            std::cerr.rdbuf(saved);
        }
    } silence;
    const std::unique_ptr<mr::CaseGenerator> generator = mr::makeGenerator(
        options.generator, model, base, options.maxChanges, options.tierSeed, options.shapes);
    return mr::tierStart(*generator, model.tierCounts, tier);
}

int run(const Options& options)
{
    if(options.fuzz)
    {
        return runFuzz(options);
    }
    if(options.tier.empty() && *options.cases == CaseKind::Generated)
    {
        return runBenchmark(options);
    }
    const std::filesystem::path dir = mr::modelDirectory(options.op);
    const mr::Model loaded = mr::loadModel(dir);
    mr::checkFingerprint(loaded, dir);
    const mr::EngineConfig config = loadEngineConfig(options, loaded);
    const mr::Case base = loaded.baseCase(config.base());
    const mr::Model model = options.narrow ? narrowedModel(options, loaded, dir, base) : loaded;
    if(options.generator == mr::SHAPES_AT_BASE
       || options.generator == mr::SETTINGS_STEPWISE_NEAR_BASE)
    {
        std::cerr << (options.generator == mr::SHAPES_AT_BASE ? "shapes seed: " : "settings seed: ")
                  << options.tierSeed.value_or(model.seed) << " ("
                  << (options.tierSeed ? "command line" : "model") << ")\n";
    }
    mr::Selection selection = options.selection;
    selection.shard = mr::shardFromEnvironment();
    std::vector<mr::Pin> pins;
    std::vector<std::size_t> pinOrder;
    std::vector<mr::GapCase> gapCases;
    std::vector<std::string> gapSummary;
    mr::PositionRange generated;
    if(*options.cases == CaseKind::ModelReferenceGaps)
    {
        gapCases = mr::modelReferenceGapCases(loaded, gapSummary);
    }
    else if(*options.cases == CaseKind::Pins)
    {
        pins = mr::loadPins(loaded, dir);
        pinOrder = mr::pinsOfTier(pins, options.tier, options.increment);
    }
    else
    {
        const std::size_t tier = tierIndexOf(options.tier);
        std::optional<std::uint64_t> start;
        if(options.increment && tier < mr::TIER_NAMES.size())
        {
            start = silentTierStart(options, model, base, tier);
        }
        generated
            = mr::RunSequence(model, options.tier, options.increment, selection, start).generated();
    }

    if(options.list)
    {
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
        forEachSelected(
            options,
            model,
            base,
            pins,
            pinOrder,
            gapCases,
            generated,
            selection,
            [&](std::uint64_t, const mr::Case& c, const mr::Pin* pin, const std::string& gaps) {
                writeRow(listOut, model, c, pin, gaps);
            });
        for(const std::string& line : gapSummary)
        {
            std::cerr << line << "\n";
        }
        listOut.flush();
        if(!listOut)
        {
            std::cerr << "write error on the case list\n";
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }

    std::ofstream records = mr::openRecords(options.reportDir, selection.shard, false);
    const bool probe = !options.probeName.empty();
    CaseRunner runner(options, model, dir, config, records, !probe && options.ledgerDelta);
    std::map<std::string, bool> pinNamesEngine;
    const std::string platform = hipdnn_integration_tests::currentPlatform();
    for(const mr::Pin& pin : pins)
    {
        pinNamesEngine[pin.id]
            = mr::pinNamesEngine(pin, options.executor.engine, runner.gpuArch(), platform);
    }
    std::cout << "MR-RUN op=" << options.op << " tier=" << options.tier
              << " generator=" << options.generator << " engine=" << options.executor.engine
              << " gpu=" << runner.gpuArch() << " base="
              << (*options.cases == CaseKind::ModelReferenceGaps || config.base().empty()
                      ? "plain"
                      : config.base())
              << " envelope=" << runner.envelopeName();
    if(options.narrow)
    {
        std::cout << " narrow";
    }
    if(probe)
    {
        std::cout << " probe=" << options.probeName;
    }
    std::cout << "\n";
    forEachSelected(
        options,
        model,
        base,
        pins,
        pinOrder,
        gapCases,
        generated,
        selection,
        [&](std::uint64_t j, const mr::Case& c, const mr::Pin* pin, const std::string& gaps) {
            runner.run(j, c, pin, pin != nullptr && pinNamesEngine[pin->id], gaps);
        });
    for(const std::string& line : gapSummary)
    {
        std::cout << line << "\n";
    }
    runner.printSummary();
    if(probe)
    {
        return runner.anyFailed() ? EXIT_FAILURE : EXIT_SUCCESS;
    }
    const mr::Ledger& ledger = runner.ledger();
    std::cout << "MR-LEDGER add=" << ledger.addedCount() << " remove=" << ledger.removedCount()
              << "\n";
    if(!options.reportDir.empty())
    {
        mr::writeLedgerDeltaFiles(
            options.reportDir,
            selection.shard,
            options.ledgerDelta,
            ledger.deltaJson(options.op),
            mr::pinEngineProposalJson(
                options.op, options.executor.engine, runner.gpuArch(), runner.proposedPins()));
    }
    return runner.anyFailed() ? EXIT_FAILURE : EXIT_SUCCESS;
}

} // namespace

int main(int argc, char** argv)
{
    const std::optional<Options> options = parseOptions(argc, argv);
    if(!options)
    {
        return EXIT_USAGE;
    }
    const bool needsGpu = !options->list
                          && (options->fuzz || !options->tier.empty()
                              || *options->cases == CaseKind::ModelReferenceGaps);
    if(needsGpu)
    {
        int deviceCount = 0;
        const hipError_t deviceStatus = hipGetDeviceCount(&deviceCount);
        if(deviceStatus == hipErrorNoDevice || deviceCount == 0)
        {
            std::cout << "No HIP devices available; skipping " << argv[0] << "\n";
            return EXIT_SKIP;
        }
    }
    try
    {
        return run(*options);
    }
    catch(const hipdnn_integration_tests::bundle::DumpError& e)
    {
        std::string reason = e.what();
        std::replace(reason.begin(), reason.end(), '\n', ' ');
        std::replace(reason.begin(), reason.end(), '\r', ' ');
        std::cerr << "hipdnn_model_runner_tests: tensor dump failed: " << reason << "\n";
        return EXIT_DUMP_FAILURE;
    }
    catch(const std::exception& e)
    {
        std::cerr << "hipdnn_model_runner_tests: " << e.what() << "\n";
        return EXIT_FAILURE;
    }
}
