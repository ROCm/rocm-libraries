// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// C++ half of the Winograd geometry harness (winograd_harness.py): reads the cases on stdin
// ("<graph>\t<dir>\t<N C K H W KH KW sH sW pH pW dH dW G dtype xnchw>\t<label>") and writes
// one record per case in the Python half's format, computed by
// packs/ConvWinogradGeometry.hpp. Build (no HIP needed):
//   g++ -std=c++17 -O2 -I<hip-kernel-provider>/src winograd_harness.cpp
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "engines/kernel_ingestor_engine/packs/ConvWinogradGeometry.hpp"

namespace wino = hip_kernel_provider::kernel_ingestor_engine::conv_wino;

namespace
{

const char* bufName(wino::Buf b)
{
    switch(b)
    {
    case wino::Buf::X:
        return "X";
    case wino::Buf::W:
        return "W";
    case wino::Buf::Y:
        return "Y";
    case wino::Buf::U:
        return "U";
    case wino::Buf::V:
        return "V";
    case wino::Buf::M:
        return "M";
    case wino::Buf::E:
    default:
        return "E";
    }
}

std::string record(const std::string& label,
                   const std::string& dir,
                   const wino::Problem& p,
                   const std::string& dtype,
                   bool xNchw)
{
    const auto in = wino::parseInstance(label);
    if(!in || in->io != dtype || (in->k2.nchw && !xNchw))
    {
        return "D";
    }
    const auto plan = wino::plan(*in, p, dir == "dgrad", in->k2.nchw);
    if(!plan)
    {
        return "D";
    }
    std::ostringstream out;
    out << "A c=" << plan->chunks << " ws=";
    const char* names[4] = {"U", "V", "M", "e"};
    for(size_t i = 0; i < 4; ++i)
    {
        out << (i ? "," : "") << names[i] << ":" << plan->workspace[i].first << ":"
            << plan->workspace[i].second;
    }
    out << " wsb=" << plan->workspaceBytes << " xc=" << plan->xChunkBytes
        << " yc=" << plan->yChunkBytes;
    for(const auto& s : plan->steps)
    {
        out << " " << s.launch << "@" << s.chunk << ":" << s.grid[0] << "," << s.grid[1] << ","
            << s.grid[2] << ":" << s.block << ":";
        for(size_t i = 0; i < s.args.size(); ++i)
        {
            const auto& a = s.args[i];
            out << (i ? "|" : "") << a.name << "=";
            if(a.pointer)
            {
                out << "*" << bufName(a.buf) << "+" << a.offset;
            }
            else
            {
                out << a.value;
            }
        }
    }
    return out.str();
}

} // namespace

int main()
{
    std::ios::sync_with_stdio(false);
    std::string line;
    while(std::getline(std::cin, line))
    {
        std::istringstream cols(line);
        std::string name, dir, prob, label;
        std::getline(cols, name, '\t');
        std::getline(cols, dir, '\t');
        std::getline(cols, prob, '\t');
        std::getline(cols, label, '\t');
        std::istringstream v(prob);
        wino::Problem p{};
        std::string dtype;
        int64_t xn = 0;
        v >> p.n >> p.c >> p.k >> p.hi >> p.wi >> p.y >> p.x >> p.strideH >> p.strideW >> p.padH
            >> p.padW >> p.dilationH >> p.dilationW >> p.groups >> dtype >> xn;
        std::cout << name << "\t" << label << "\t" << record(label, dir, p, dtype, xn != 0)
                  << "\n";
    }
    return 0;
}
