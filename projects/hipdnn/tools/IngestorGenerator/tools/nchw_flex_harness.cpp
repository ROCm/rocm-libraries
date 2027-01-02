// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// C++ half of the flex geometry harness (nchw_flex_harness.py): reads its cases on stdin
// and writes one record per case from packs/ConvFlexGeometry.hpp, in the Python
// records' format. Usage: nchw_flex_harness < cases.tsv > cpp.tsv (the direction is the
// cases file's first line, "#direction\t{fwd|dgrad}"; an argument, if given, must match it)
//   g++ -std=c++17 -O2 -I<tree>/dnn-providers/hip-kernel-provider/src nchw_flex_harness.cpp

#include <iostream>
#include <sstream>
#include <string>

#include "engines/kernel_ingestor_engine/packs/ConvFlexGeometry.hpp"

namespace flex = hip_kernel_provider::kernel_ingestor_engine::conv_flex;
namespace native = hip_kernel_provider::kernel_ingestor_engine::conv_nchw_native;

namespace
{

template <typename Range>
std::string join(const Range& values)
{
    std::ostringstream out;
    bool first = true;
    for(const auto value : values)
    {
        out << (first ? "" : ",") << value;
        first = false;
    }
    return out.str();
}

std::string
    record(const std::string& direction, const std::string& problemText, const std::string& label)
{
    std::istringstream in(problemText);
    native::Problem p{};
    std::string dtype;
    in >> p.n >> p.c >> p.k >> p.h >> p.w >> p.kh >> p.kw >> p.strideH >> p.strideW >> p.padH
        >> p.padW >> p.dilH >> p.dilW >> p.groups >> dtype;
    const auto instance = flex::parseInstance(label);
    if(!instance)
    {
        return "X(label)";
    }
    if(dtype != instance->label.dtype)
    {
        return "D";
    }
    const auto plan
        = direction == "dgrad" ? flex::dgradPlan(*instance, p) : flex::fwdPlan(*instance, p);
    if(!plan)
    {
        return "D";
    }
    std::ostringstream out;
    out << "A|" << (plan->abi == flex::Abi::DGRAD ? "dgrad" : "fwd") << "|";
    if(plan->transposeGrid)
    {
        out << "T:" << join(*plan->transposeGrid) << ":" << plan->transposeBlock << ":"
            << join(plan->transposeArgs) << ";";
    }
    out << "C:" << join(plan->grid) << ":" << plan->block << ":" << join(plan->kernargs);
    if(plan->reduceGrid)
    {
        out << ";R:" << join(*plan->reduceGrid) << ":" << flex::SPLIT_REDUCE_THREADS << ":"
            << join(plan->reduceKernargs);
    }
    out << "|" << plan->workspaceBytes << "|" << (plan->transposeGrid ? plan->transposeBytes : 0);
    return out.str();
}

} // namespace

int main(int argc, char** argv)
{
    // The cases file names its direction on its first line; a mismatching or missing one
    // is refused (the records of one direction compared with the other's are noise).
    std::string line;
    std::string direction;
    if(std::getline(std::cin, line) && line.rfind("#direction\t", 0) == 0)
    {
        direction = line.substr(std::string("#direction\t").size());
    }
    if((direction != "fwd" && direction != "dgrad") || (argc > 1 && argv[1] != direction))
    {
        std::cerr << "the cases file must start with #direction<TAB>{fwd|dgrad}"
                  << (argc > 1 ? " matching the argument" : "") << "\n";
        return 2;
    }
    while(std::getline(std::cin, line))
    {
        const auto a = line.find('\t');
        const auto b = line.find('\t', a + 1);
        const auto name = line.substr(0, a);
        const auto label = line.substr(b + 1);
        std::cout << name << "\t" << label << "\t"
                  << record(direction, line.substr(a + 1, b - a - 1), label) << "\n";
    }
    return 0;
}
