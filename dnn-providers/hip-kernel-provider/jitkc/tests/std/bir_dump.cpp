// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT
// jitkc_bir_dump: runs only the front end (descriptor + knobs -> BIR) of a compile, no LLVM.
// The byte-identity harness for std migrations uses it as its first tier: the same
// compiler turns the same BIR into the same code object, so a variant whose BIR text is identical
// before and after a std change has an identical code object, and only variants whose BIR differs
// need the full compile (bytecmp). The generator runs ~20-100x faster than the full compile.
//
//   jitkc_bir_dump <descriptor.jitkcd.json> <target> <std_dir> [--text]
//     stdin:  one knob JSON object per line ({} = defaults)
//     stdout: one line per input line: "<fnv1a64 of the BIR text>" or "FAIL <stage>" (a variant both
//             trees decline at the same stage compares equal); --text prints
//             the BIR text (or diagnostic) after each line, ended by a line "@@END".
#include "core/compiler.h"
#include "ir/bir_analysis.h"
#include <nlohmann/json.hpp>

#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

namespace
{

std::string readAll(const std::string& p)
{
    const std::ifstream f(p, std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string fnv(const std::string& s)
{
    uint64_t h = 1469598103934665603ull;
    for(const unsigned char c : s)
    {
        h ^= c;
        h *= 1099511628211ull;
    }
    std::array<char, 17> buf{};
    std::snprintf(buf.data(), buf.size(), "%016llx", static_cast<unsigned long long>(h));
    return buf.data();
}

int run(int argc, char** argv)
{
    if(argc < 4)
    {
        std::fprintf(
            stderr,
            "usage: jitkc_bir_dump <descriptor> <target> <std_dir> [--text] < knob-json-lines\n");
        return 2;
    }
    const std::string descPath = argv[1];
    const std::string target = argv[2];
    const std::string stdDir = argv[3];
    const bool text = argc > 4 && std::string(argv[4]) == "--text";
    const bool analyze = argc > 4 && std::string(argv[4]) == "--analyze";
    jitkc::desc::Descriptor d;
    if(const auto e = jitkc::desc::parseDescriptor(readAll(descPath), d); !e.empty())
    {
        std::fprintf(stderr, "descriptor: %s\n", e.c_str());
        return 1;
    }
    const std::filesystem::path dir = std::filesystem::path(descPath).parent_path();
    const std::string kernelText = readAll((dir / d.kernelFile).string());
    jitkc::desc::KernelFile kf;
    if(const auto e = jitkc::desc::parseKernelFile(kernelText, kf); !e.empty())
    {
        std::fprintf(stderr, "kernel file: %s\n", e.c_str());
        return 1;
    }
    std::string line;
    while(std::getline(std::cin, line))
    {
        jitkc::CompileRequest req;
        req.descriptor = &d;
        req.kernelFile = &kf;
        req.kernelText = kernelText;
        req.target = target;
        req.modules.stdDir = stdDir;
        for(const std::string& p : d.modulePaths)
        {
            req.modules.roots.push_back((dir / p).lexically_normal().string());
        }
        nlohmann::json kj = nlohmann::json::parse(line.empty() ? "{}" : line);
        for(auto it = kj.begin(); it != kj.end(); ++it)
        {
            if(it->is_boolean())
            {
                req.knobs[it.key()] = jitkc::desc::Val(it->get<bool>());
            }
            else if(it->is_number_integer())
            {
                req.knobs[it.key()] = jitkc::desc::Val(it->get<int64_t>());
            }
            else
            {
                req.knobs[it.key()] = jitkc::desc::Val(it->get<std::string>());
            }
        }
        std::string bir;
        std::string analysisJson;
        std::string diag;
        jitkc::PreparedCompile p;
        jitkc::Stage st = jitkc::prepareCompile(req, "bir-dump", p, diag);
        if(st == jitkc::Stage::OK)
        {
            jitkc::Generator lua = jitkc::jklGenerator(kf, d.kernelFile);
            req.generator = [&](jitkc::GenContext& gc) -> std::string {
                if(std::string e = lua(gc); !e.empty())
                {
                    return e;
                }
                if(!gc.b.ok())
                {
                    return "kernel code: " + gc.b.error();
                }
                bir = jitkc::ir::print(gc.b.kernel());
                if(analyze)
                {
                    const auto* ti = jitkc::desc::findTarget(target);
                    analysisJson = jitkc::ir::analyzeBir(gc.b.kernel(), *ti).json();
                }
                return "@@bir-dump-stop";
            };
            jitkc::Artifact art;
            st = jitkc::compilePrepared(req, p, art, diag);
            if(diag == "@@bir-dump-stop")
            {
                st = jitkc::Stage::OK;
            }
        }
        if(st == jitkc::Stage::OK)
        {
            if(analyze)
            {
                std::printf("%s\n", analysisJson.c_str());
            }
            else
            {
                std::printf("%s\n", fnv(bir).c_str());
            }
            if(text)
            {
                std::printf("%s\n@@END\n", bir.c_str());
            }
        }
        else
        {
            std::printf("FAIL %d\n",
                        static_cast<int>(st)); // the stage only: diagnostics quote line numbers
            if(text)
            {
                std::printf("%s\n@@END\n", diag.c_str());
            }
        }
        std::fflush(stdout);
    }
    return 0;
}

} // namespace

int main(int argc, char** argv)
{
    try
    {
        return run(argc, argv);
    }
    catch(const std::exception& e)
    {
        std::fprintf(stderr, "jitkc_bir_dump: %s\n", e.what());
    }
    catch(...)
    {
        std::fprintf(stderr, "jitkc_bir_dump: unknown exception\n");
    }
    return 1;
}
