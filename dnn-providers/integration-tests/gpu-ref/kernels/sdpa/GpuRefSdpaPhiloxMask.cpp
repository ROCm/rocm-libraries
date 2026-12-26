// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

// Philox dropout keep mask of the hipDNN SDPA semantics (SEM-015). Compiled via HipRTC without
// defines.
//
// Fills a packed float mask [rows, seqKv] (rows = B * H_q * Sq) with 1.0 for a kept element and
// 0.0 for a dropped one. Row r, group g of ceil(seqKv / 4) holds the four words of Philox4x32-10
// at counter offset + r * ceil(seqKv / 4) + g under the key (seed low, seed high); word j mod 4
// belongs to column j. An element is kept iff its word, read as int32, exceeds the threshold.
// One thread draws one counter and writes up to four elements; the grid is capped, so a thread
// loops over counters with the grid's stride.

#include "GpuRefSdpaArgs.h"

extern "C" __global__ void sdpaPhiloxMaskRef(SdpaPhiloxMaskArgs args)
{
    const unsigned long long seqKv = static_cast<unsigned long long>(args.seqKv);
    const unsigned long long groupsPerRow = (seqKv + 3ULL) / 4ULL;
    const unsigned long long rows = static_cast<unsigned long long>(args.rows);
    const unsigned long long totalGroups = rows * groupsPerRow;
    const unsigned long long stride
        = static_cast<unsigned long long>(gridDim.x) * static_cast<unsigned long long>(blockDim.x);

    for(unsigned long long group
        = static_cast<unsigned long long>(blockIdx.x) * static_cast<unsigned long long>(blockDim.x)
          + static_cast<unsigned long long>(threadIdx.x);
        group < totalGroups;
        group += stride)
    {
        const unsigned long long counter = args.offset + group;
        unsigned int c0 = static_cast<unsigned int>(counter);
        unsigned int c1 = static_cast<unsigned int>(counter >> 32);
        unsigned int c2 = 0U;
        unsigned int c3 = 0U;
        unsigned int key0 = static_cast<unsigned int>(args.seed);
        unsigned int key1 = static_cast<unsigned int>(args.seed >> 32);
        for(int round = 0; round < 10; ++round)
        {
            const unsigned long long product0 = 0xD2511F53ULL * c0;
            const unsigned long long product1 = 0xCD9E8D57ULL * c2;
            const unsigned int n0 = static_cast<unsigned int>(product1 >> 32) ^ c1 ^ key0;
            const unsigned int n1 = static_cast<unsigned int>(product1);
            const unsigned int n2 = static_cast<unsigned int>(product0 >> 32) ^ c3 ^ key1;
            const unsigned int n3 = static_cast<unsigned int>(product0);
            c0 = n0;
            c1 = n1;
            c2 = n2;
            c3 = n3;
            key0 += 0x9E3779B9U;
            key1 += 0xBB67AE85U;
        }
        const unsigned int words[4] = {c0, c1, c2, c3};

        const unsigned long long row = group / groupsPerRow;
        const unsigned long long firstColumn = (group % groupsPerRow) * 4ULL;
        float* out = args.mask + row * seqKv + firstColumn;
        for(unsigned int r = 0; r < 4U && firstColumn + r < seqKv; ++r)
        {
            out[r] = static_cast<int>(words[r]) > args.threshold ? 1.0F : 0.0F;
        }
    }
}
