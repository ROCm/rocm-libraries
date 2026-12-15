// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// C++ half of the native-NCHW geometry harness (nchw_native_harness.py): reads the
// cases on stdin ("<graph>\t<N C K H W KH KW sH sW pH pW dH dW G dtype>\t<label>") and
// writes one record per case in the Python half's format, computed by
// packs/ConvNchwNativeGeometry.hpp. Build (no HIP needed):
//   g++ -std=c++17 -O2 -I<hip-kernel-provider>/src nchw_native_harness.cpp
#include <iostream>
#include <sstream>
#include <string>

#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeGeometry.hpp"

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

std::string record(const native::FwdInstance& instance,
                   const native::Problem& problem,
                   const std::string& dtype)
{
    if(dtype != instance.label.dtype)
    {
        return "D";
    }
    const auto plan = native::fwdPlan(instance, problem);
    if(!plan)
    {
        return "D";
    }
    std::ostringstream out;
    out << "A|" << join(plan->conv.grid) << "|" << plan->conv.block << "|"
        << join(plan->convArgs) << "|" << join(plan->convBytes) << "|";
    if(plan->reduce)
    {
        out << join(plan->reduce->grid) << "|" << plan->reduce->block << "|"
            << join(plan->reduceArgs) << "|" << join(plan->reduceBytes) << "|";
    }
    else
    {
        out << "-|-|-|-|";
    }
    const auto staging = native::weightStaging(*plan, problem);
    out << plan->splitWorkspaceBytes << "|"
        << (plan->weightLayout == native::WeightLayout::KRSC ? "KRSC" : "KCYX") << "|"
        << plan->weightCAlign << "|" << plan->weightBytes << "|";
    const std::array<int64_t, 10> stage{staging.staged ? 1 : 0,
                                        staging.transpose ? 1 : 0,
                                        staging.pad ? 1 : 0,
                                        staging.batch,
                                        staging.rows,
                                        staging.cols,
                                        staging.kernelOffset,
                                        staging.transposeOffset,
                                        staging.transposeBytes,
                                        staging.workspaceBytes};
    out << join(stage) << "|";
    if(plan->subsample)
    {
        out << join(plan->subsample->launch.grid) << "|" << plan->subsample->launch.block << "|"
            << join(plan->subsample->args);
    }
    else
    {
        out << "-";
    }
    return out.str();
}

} // namespace

int main()
{
    std::string line;
    std::string lastLabel;
    std::optional<native::FwdInstance> instance;
    while(std::getline(std::cin, line))
    {
        std::istringstream fields(line);
        std::string name;
        std::string problemText;
        std::string label;
        std::getline(fields, name, '\t');
        std::getline(fields, problemText, '\t');
        std::getline(fields, label, '\t');
        std::istringstream values(problemText);
        native::Problem p{};
        std::string dtype;
        values >> p.n >> p.c >> p.k >> p.h >> p.w >> p.kh >> p.kw >> p.strideH >> p.strideW
            >> p.padH >> p.padW >> p.dilH >> p.dilW >> p.groups >> dtype;
        if(label != lastLabel)
        {
            instance = native::parseFwdInstance(label);
            lastLabel = label;
        }
        std::cout << name << '\t' << label << '\t'
                  << (instance ? record(*instance, p, dtype) : std::string("X(unparsed)"))
                  << '\n';
    }
    return 0;
}
