// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <chrono>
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
#include <string>
#include <vector>

#include <argparse.hpp>

#include "common/PlatformUtils.hpp"
#include "model-runner/CaseExecutor.hpp"
#include "model-runner/CaseKey.hpp"
#include "model-runner/Coverage.hpp"
#include "model-runner/EngineConfig.hpp"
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
    std::set<std::uint64_t> checkpoints;
    mr::ExecutorOptions executor;
    std::string reportDir;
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
        .help("case generator: plan, poc or random; without --tier it runs the benchmark");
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
    parser.add_argument("--report-dir").help("directory for records.jsonl and ledger-delta.json");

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
    if(options.executor.engine == "GPU_REF" && options.executor.oracle == mr::OracleKind::Gpu)
    {
        std::cerr << "--engine GPU_REF needs --oracle cpu: the GPU reference cannot check itself\n";
        return std::nullopt;
    }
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
    if(parser.is_used("--report-dir"))
    {
        options.reportDir = parser.get<std::string>("--report-dir");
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

    if(!options.generator.empty() && options.generator != "plan" && options.generator != "poc"
       && options.generator != "random")
    {
        std::cerr << "--generator must be plan, poc or random\n";
        return std::nullopt;
    }
    if(options.tier.empty())
    {
        if(options.generator.empty())
        {
            std::cerr << "give --tier, or --generator for the benchmark\n";
            return std::nullopt;
        }
        if(!options.selection.count)
        {
            std::cerr << "the benchmark needs --count\n";
            return std::nullopt;
        }
        return options;
    }
    if(options.generator.empty())
    {
        std::cerr << "--tier needs --generator plan, poc or random\n";
        return std::nullopt;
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
    const mr::Model model = mr::loadModel(mr::modelDirectory(options.op));
    const mr::Case base = model.baseCase();
    const mr::detail::CaseBuilder builder(model, base);
    const mr::PairCoverage validPairs(model, builder);

    std::unique_ptr<mr::CaseGenerator> generator;
    if(options.generator == "plan")
    {
        generator = mr::makePlanGenerator(model, base, validPairs);
    }
    else if(options.generator == "poc")
    {
        generator = mr::makePocGenerator(model, base);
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

void writeRow(std::ostream& out, const mr::Model& model, const mr::Case& c, const std::string& pin)
{
    const std::uint64_t key = mr::caseKeyOf(model, c);
    out << mr::caseName(model, c, key) << ' ' << mr::toHex16(key) << ' '
        << mr::caseValues(model, c);
    if(!pin.empty())
    {
        out << " pin=" << pin;
    }
    out << '\n';
}

// Calls `visit` for every selected position of the run, in order, with its case and pin id.
// Returns false when the generator ends before the run does.
bool forEachSelected(
    const Options& options,
    const mr::Model& model,
    const mr::Case& base,
    const std::vector<mr::Pin>& pins,
    const mr::RunSequence& sequence,
    const mr::Selection& selection,
    const std::function<void(std::uint64_t, const mr::Case&, const std::string&)>& visit)
{
    const mr::PositionRange generated = sequence.generated();
    const std::uint64_t generatedCount = generated.end - generated.begin;
    if(selection.start < generatedCount)
    {
        const std::unique_ptr<mr::CaseGenerator> generator
            = mr::makeGenerator(options.generator, model, base);
        mr::Case c;
        for(std::uint64_t p = 0; p < generated.end; ++p)
        {
            if(!generator->next(c))
            {
                std::cerr << "generator " << options.generator << " gives " << p
                          << " cases; the run needs " << generated.end << "\n";
                return false;
            }
            if(p < generated.begin)
            {
                continue;
            }
            const std::uint64_t j = p - generated.begin;
            if(selection.pastEnd(j))
            {
                break;
            }
            if(selection.selects(j))
            {
                visit(j, c, "");
            }
        }
    }
    for(std::uint64_t j = generatedCount; j < sequence.size() && !selection.pastEnd(j); ++j)
    {
        if(selection.selects(j))
        {
            const mr::Pin& pin = pins[sequence.pinIndex(j)];
            visit(j, pin.values, pin.id);
        }
    }
    return true;
}

int run(const Options& options)
{
    if(options.tier.empty())
    {
        return runBenchmark(options);
    }
    const std::filesystem::path dir = mr::modelDirectory(options.op);
    const mr::Model model = mr::loadModel(dir);
    mr::checkFingerprint(model, dir);
    const std::vector<mr::Pin> pins = mr::loadPins(model, dir);
    mr::Selection selection = options.selection;
    selection.shard = mr::shardFromEnvironment();
    const mr::RunSequence sequence(model, pins, options.tier, options.increment, selection);
    mr::EngineConfig config;
    if(!options.executor.testConfig.empty())
    {
        config = mr::EngineConfig(options.executor.testConfig, model, options.op, std::cerr);
    }
    const mr::Case base = model.baseCase(config.base());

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
        const bool complete
            = forEachSelected(options,
                              model,
                              base,
                              pins,
                              sequence,
                              selection,
                              [&](std::uint64_t, const mr::Case& c, const std::string& pin) {
                                  writeRow(listOut, model, c, pin);
                              });
        listOut.flush();
        if(!listOut)
        {
            std::cerr << "write error on the case list\n";
            return EXIT_FAILURE;
        }
        return complete ? EXIT_SUCCESS : EXIT_FAILURE;
    }

    std::ofstream records;
    if(!options.reportDir.empty())
    {
        std::filesystem::create_directories(options.reportDir);
        const std::filesystem::path file
            = std::filesystem::path(options.reportDir) / "records.jsonl";
        records.open(file, std::ios::binary | std::ios::trunc);
        if(!records)
        {
            std::cerr << "cannot write " << file.string() << "\n";
            return EXIT_FAILURE;
        }
    }
    mr::CaseExecutor executor(model, dir, options.executor);
    const std::string platform = hipdnn_integration_tests::currentPlatform();
    mr::Ledger ledger = mr::Ledger::load(
        dir / "ledger.support.json", options.executor.engine, executor.gpuArch());
    std::map<std::string, bool> pinNamesEngine;
    for(const mr::Pin& pin : pins)
    {
        pinNamesEngine[pin.id]
            = std::find(pin.engines.begin(), pin.engines.end(), options.executor.engine)
              != pin.engines.end();
    }
    std::cout << "MR-RUN op=" << options.op << " tier=" << options.tier
              << " generator=" << options.generator << " engine=" << options.executor.engine
              << " gpu=" << executor.gpuArch()
              << " base=" << (config.base().empty() ? "plain" : config.base()) << "\n";
    mr::RunSummary summary;
    std::uint64_t validateRefused = 0;
    std::uint64_t referenceUnsupported = 0;
    bool anyFailed = false;
    const bool complete
        = forEachSelected(options,
                          model,
                          base,
                          pins,
                          sequence,
                          selection,
                          [&](std::uint64_t j, const mr::Case& c, const std::string& pin) {
                              const auto begin = std::chrono::steady_clock::now();
                              const std::uint64_t key = mr::caseKeyOf(model, c);
                              mr::CaseRecord record;
                              record.op = options.op;
                              record.name = mr::caseName(model, c, key);
                              record.key = mr::toHex16(key);
                              record.engine = options.executor.engine;
                              record.gpu = executor.gpuArch();
                              record.position = j;
                              record.pin = pin;
                              record.values = mr::caseValues(model, c);
                              mr::VerdictResult verdict;
                              if(const auto hit = config.findSkip(c, executor.gpuArch(), platform))
                              {
                                  verdict = mr::skippedVerdict(*hit);
                              }
                              else
                              {
                                  const mr::CaseOutcome outcome = executor.run(c, key, record.name);
                                  mr::VerdictContext context;
                                  context.inLedger = ledger.contains(record.key);
                                  context.pinRequiresEngine = !pin.empty() && pinNamesEngine[pin];
                                  verdict = mr::verdictOf(outcome, context);
                                  record.validateRefused = outcome.validateRefused;
                                  validateRefused += outcome.validateRefused ? 1 : 0;
                                  if(outcome.oracle == mr::CaseOutcome::Oracle::Unsupported)
                                  {
                                      ++referenceUnsupported;
                                  }
                                  if(verdict.cause == "accepted")
                                  {
                                      ledger.noteAcceptedCorrect(record.key);
                                  }
                                  else if(!outcome.accepted && outcome.graphBuilt)
                                  {
                                      ledger.noteDeclined(record.key);
                                  }
                              }
                              record.verdict = verdict.verdict;
                              record.cause = verdict.cause;
                              record.ticket = verdict.ticket;
                              record.detail = verdict.detail;
                              record.wallMs = std::chrono::duration<double, std::milli>(
                                                  std::chrono::steady_clock::now() - begin)
                                                  .count();
                              summary.add(verdict.verdict, verdict.cause);
                              anyFailed = anyFailed || verdict.fails;
                              std::cout << mr::mrLine(record) << "\n" << std::flush;
                              if(records.is_open())
                              {
                                  records << mr::toJsonLine(record) << "\n" << std::flush;
                              }
                          });
    summary.print(std::cout);
    std::cout << "MR-SUMMARY reference_unsupported=" << referenceUnsupported << "\n";
    std::cout << "MR-SUMMARY validate_refused=" << validateRefused << "\n";
    std::cout << "MR-LEDGER add=" << ledger.addedCount() << " remove=" << ledger.removedCount()
              << "\n";
    if(!options.reportDir.empty())
    {
        const std::filesystem::path file
            = std::filesystem::path(options.reportDir) / "ledger-delta.json";
        std::ofstream delta(file, std::ios::binary | std::ios::trunc);
        delta << ledger.deltaJson(options.op) << "\n";
        if(!delta)
        {
            std::cerr << "cannot write " << file.string() << "\n";
            return EXIT_FAILURE;
        }
    }
    return complete && !anyFailed ? EXIT_SUCCESS : EXIT_FAILURE;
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
