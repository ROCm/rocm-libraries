// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

// Writes the identity paged-KV metadata the unified attention kernels read, on the stream,
// from scalars alone:
//
//   block_tables[i]     = i             i in [0, blockTableEntries)  (the cache IS the K/V tensor)
//   seq_lens[b]         = seqLenKv      b in [0, batch)
//   query_start_len[b]  = b * seqLenQ   b in [0, batch]
//
// A null array is skipped, so a pack that needs only some of them passes null for the rest.
// The host checked that every value and index fits int32 (unifiedAttentionIdentityFill), and
// the grid-stride index is 64-bit, so the loop bound cannot overflow on the last stride.
//
// Embedded and compiled with HIPRTC for the plan's device at plan build; launched before the
// attention kernels on the same stream.
extern "C" __global__ void unifiedAttentionIdentityMetadata(int* __restrict__ blockTables,
                                                            int blockTableEntries,
                                                            int* __restrict__ seqLens,
                                                            int* __restrict__ queryStartLen,
                                                            int batch,
                                                            int seqLenKv,
                                                            int seqLenQ)
{
    const long long first = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;

    if(blockTables != nullptr)
    {
        for(long long i = first; i < blockTableEntries; i += stride)
        {
            blockTables[i] = static_cast<int>(i);
        }
    }
    if(seqLens != nullptr)
    {
        for(long long b = first; b < batch; b += stride)
        {
            seqLens[b] = seqLenKv;
        }
    }
    if(queryStartLen != nullptr)
    {
        for(long long b = first; b <= batch; b += stride)
        {
            queryStartLen[b] = static_cast<int>(b * seqLenQ);
        }
    }
}
