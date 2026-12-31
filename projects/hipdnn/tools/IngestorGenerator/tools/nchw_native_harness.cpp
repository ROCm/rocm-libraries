// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// C++ half of the native-NCHW geometry harness (nchw_native_harness.py): reads the
// cases on stdin ("<graph>\t<N C K H W KH KW sH sW pH pW dH dW G dtype>\t<label>") and
// writes one record per case in the Python half's format, computed by
// packs/ConvNchwNativeFwdGeometry.hpp. Build (no HIP needed):
//   g++ -std=c++17 -O2 -I<hip-kernel-provider>/src nchw_native_harness.cpp
#include <array>
#include <cstdint>
#include <iostream>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeFwdGeometry.hpp"
#include "engines/kernel_ingestor_engine/packs/ConvNchwNativeWgradGeometry.hpp"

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
    out << "A|" << join(plan->conv.grid) << "|" << plan->conv.block << "|" << join(plan->convArgs)
        << "|" << join(plan->convBytes) << "|";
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
    out << join(stage) << "|-";
    return out.str();
}

/// "[recipe:]label@split=S" -> (instance_id, split); a label without a split has split 0.
std::pair<std::string, int64_t> wgradEntry(const std::string& label)
{
    const auto at = label.find("@split=");
    if(at == std::string::npos)
    {
        return {label, 0};
    }
    return {label.substr(0, at), std::stoll(label.substr(at + 7))};
}

/// Whether @p label names a wgrad catalog entry (the label after any recipe prefix).
bool isWgradLabel(const std::string& label)
{
    const auto colon = label.find(':');
    const auto bare = colon != std::string::npos && colon < 5 ? label.substr(colon + 1) : label;
    return bare.rfind("wgrad-", 0) == 0;
}

/// The wgrad plan as the Python half's wgrad_record writes it.
std::string wgradRecord(const native::WgradInstance& instance,
                        const native::Problem& problem,
                        const std::string& dtype)
{
    if(dtype != instance.label.dtype)
    {
        return "D";
    }
    const auto plan = native::wgradPlan(instance, problem);
    if(!plan)
    {
        return "D";
    }
    std::ostringstream out;
    out << "A|zero=" << (plan->zeroDw ? 1 : 0) << "|ws=" << plan->workspaceBytes;
    if(plan->zeroWsBytes > 0)
    {
        out << "|zws=" << plan->zeroWsOffset << ":" << plan->zeroWsBytes;
    }
    for(const auto& step : plan->steps)
    {
        const char* kind = "";
        switch(step.kernel)
        {
        case native::WgradKernel::NCHW_WGRAD:
            kind = "nchw_wgrad";
            break;
        case native::WgradKernel::DIRECT_WGRAD:
            kind = "direct_wgrad";
            break;
        case native::WgradKernel::FOLD:
            kind = "fold";
            break;
        case native::WgradKernel::SUBSAMPLE:
            kind = "subsample";
            break;
        case native::WgradKernel::PHASE_SPLIT:
            kind = "phase_split";
            break;
        case native::WgradKernel::GATHER:
            kind = "gather";
            break;
        case native::WgradKernel::CAST:
            kind = "cast";
            break;
        }
        std::vector<std::string> pointers;
        for(const auto& operand : step.pointers)
        {
            switch(operand.buffer)
            {
            case native::WgradBuffer::DY:
                pointers.emplace_back("dy");
                break;
            case native::WgradBuffer::X:
                pointers.emplace_back("x");
                break;
            case native::WgradBuffer::DW:
                pointers.emplace_back("dw");
                break;
            case native::WgradBuffer::WORKSPACE:
                pointers.push_back("ws@" + std::to_string(operand.offset));
                break;
            }
        }
        out << "|" << kind << "/" << (step.launchName.empty() ? "-" : step.launchName) << "/"
            << join(step.launch.grid) << "/" << step.launch.block << "/";
        for(size_t i = 0; i < pointers.size(); ++i)
        {
            out << (i == 0 ? "" : ",") << pointers[i];
        }
        out << "/" << join(step.args);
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
        if(!values || label.empty())
        {
            std::cerr << "malformed case line: " << line << '\n';
            return 1;
        }
        if(isWgradLabel(label))
        {
            const auto [instanceId, split] = wgradEntry(label);
            const auto wgrad = native::parseWgradInstance(instanceId, split);
            std::cout << name << '\t' << label << '\t'
                      << (wgrad ? wgradRecord(*wgrad, p, dtype) : std::string("X(unparsed)"))
                      << '\n';
            continue;
        }
        if(label != lastLabel)
        {
            instance = native::parseFwdInstance(label);
            lastLabel = label;
        }
        std::cout << name << '\t' << label << '\t'
                  << (instance ? record(*instance, p, dtype) : std::string("X(unparsed)")) << '\n';
    }
    return 0;
}
