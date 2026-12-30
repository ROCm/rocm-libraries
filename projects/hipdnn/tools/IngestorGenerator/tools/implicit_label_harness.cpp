// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Python-vs-C++ harness of the label-carried split-K and patch forward launches
// (implicit_label_harness.py emits the cases and the rocKE records). One case per line:
//   tag tileM tileN tileK warpM warpN vecA vecB vecC grouped degree patch
//       n c k hi wi y x sH sW pH pW dH dW groups
// One record per line: tag accept [gx gy gz bx kernargs... [ks ksCount elems ws r_gx r_bx]].

#include <iostream>
#include <sstream>
#include <string>

#include "engines/kernel_ingestor_engine/packs/Gfx950ConvFwdGeometry.hpp"

namespace conv = hip_kernel_provider::kernel_ingestor_engine::gfx950_conv_fwd;

int main()
{
    std::string line;
    while(std::getline(std::cin, line))
    {
        std::istringstream in(line);
        std::string tag;
        int64_t tileM, tileN, tileK, warpM, warpN, vA, vB, vC, grouped, degree, patch;
        conv::Problem p{};
        in >> tag >> tileM >> tileN >> tileK >> warpM >> warpN >> vA >> vB >> vC >> grouped
            >> degree >> patch >> p.n >> p.c >> p.k >> p.hi >> p.wi >> p.y >> p.x >> p.strideH
            >> p.strideW >> p.padH >> p.padW >> p.dilationH >> p.dilationW >> p.groups;
        std::ostringstream out;
        out << tag;
        const auto geometry = conv::deriveGeometry(p);
        conv::AotInstance instance{
            tileM, tileN, warpM, warpN, vA, vB, vC, false, 0, 0, grouped != 0, 1};
        instance.tileK = tileK;
        instance.splitK = degree;
        instance.patch = patch != 0;
        std::optional<conv::LaunchGeometry> launch;
        std::optional<conv::ImplicitGemmKernargs> args;
        std::optional<conv::SplitKValues> split;
        if(geometry && instance.patch)
        {
            const auto folded = conv::patchFoldedProblem(p);
            if(folded && folded->c % vA == 0 && (folded->y * folded->c) % vB == 0
               && folded->k % vC == 0)
            {
                launch = conv::launchGeometry(*folded, *geometry, tileM, tileN, warpM, warpN, 64);
                args = launch ? conv::implicitGemmKernargs(*folded, *geometry, *launch)
                              : std::nullopt;
            }
        }
        else if(geometry)
        {
            launch = conv::aotInstanceLaunch(p, *geometry, instance);
            args = launch ? conv::implicitGemmKernargs(p, *geometry, *launch) : std::nullopt;
            if(args && degree > 1)
            {
                split = conv::splitKLaunch(p, *geometry, tileK, degree, *launch);
                if(!split)
                {
                    args.reset();
                }
            }
        }
        if(!args)
        {
            std::cout << tag << " 0\n";
            continue;
        }
        const auto& g = split ? split->stage1 : *launch;
        out << " 1 " << g.gridX << ' ' << g.gridY << ' ' << g.gridZ << ' ' << g.blockX;
        for(const auto v : *args)
        {
            out << ' ' << v;
        }
        if(split)
        {
            out << ' ' << split->ks << ' ' << split->ksCount << ' ' << split->elems << ' '
                << split->wsBytes << ' ' << split->stage2.gridX << ' ' << split->stage2.blockX;
        }
        std::cout << out.str() << '\n';
    }
    return 0;
}
