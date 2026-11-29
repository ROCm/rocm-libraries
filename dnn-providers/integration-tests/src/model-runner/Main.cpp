// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <optional>
#include <string>

#include <argparse.hpp>

#include "model-runner/CaseKey.hpp"
#include "model-runner/Generator.hpp"
#include "model-runner/Model.hpp"
#include "model-runner/ModelLoader.hpp"
#include "model-runner/Positions.hpp"

namespace mr = hipdnn_integration_tests::model_runner;

namespace
{

constexpr int EXIT_USAGE = 2;

struct Options
{
    std::string op;
    std::string tier;
    bool increment = false;
    bool list = false;
    std::string listFile;
    mr::Selection selection;
};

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

int run(const Options& options)
{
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
