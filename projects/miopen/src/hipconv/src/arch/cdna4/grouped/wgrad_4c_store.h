#pragma once

#include "depth_taps.h"

#include <hip/hip_runtime.h>

namespace hipconv::cdna4
{

// Adds one workgroup's dW tile of a 4-channel grouped wgrad kernel to dW with atomicAdd.
//
// The tile in LDS is K(NUM_K) × Kh(KH) × Kw(KW) × C(4) floats, consecutive filters K_STRIDE floats
// apart. It holds filters k_base to k_base + NUM_K - 1 at depth tap `tap`. dW is
// [k][kd][kh][kw][c] with c < c_per_group (2 or 4). At 2 channels per group, only the diagonal
// C(2) × K(2) sub-tiles of each 4-channel group are added.
template <int NUM_K, int KH, int KW, int K_STRIDE, int THREADS>
__device__ __forceinline__ void add_wgrad_tile_4c(float* wgrad,
                                                  const float* tile_lds,
                                                  int k_base,
                                                  int c_per_group,
                                                  int tap,
                                                  int kd,
                                                  int tid)
{
    constexpr int GROUP_SIZE = 4;
    auto add_tile            = [&]<int CPG>() {
        constexpr int TAP_SIZE = KH * KW * CPG;
        float* wgrad_tile      = wgrad + (size_t)k_base * kd * TAP_SIZE;
        auto add               = [&](auto dw_index) {
            for(int i = tid; i < NUM_K * TAP_SIZE; i += THREADS)
            {
                int k   = i / TAP_SIZE;
                int rem = i % TAP_SIZE;
                if constexpr(CPG != GROUP_SIZE)
                    rem = rem / CPG * GROUP_SIZE + k % GROUP_SIZE / CPG * CPG + rem % CPG;
                atomicAdd(&wgrad_tile[dw_index(i)], tile_lds[k * K_STRIDE + rem]);
            }
        };
        // Branching on the uniform kd keeps dw_tap_index out of the conv2d (kd == 1) loop.
        if(kd == 1)
            add([](int i) { return i; });
        else
            add([&](int i) { return dw_tap_index<TAP_SIZE>(i, tap, kd); });
    };
    if(c_per_group == 2)
        add_tile.template operator()<2>();
    else
        add_tile.template operator()<GROUP_SIZE>();
}

} // namespace hipconv::cdna4
