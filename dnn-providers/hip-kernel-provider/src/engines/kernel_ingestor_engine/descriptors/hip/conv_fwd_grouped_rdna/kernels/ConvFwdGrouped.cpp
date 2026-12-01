// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier:  MIT

#include <hip/hip_runtime.h>

// Forward convolution with few channels per group, direct on plain FMA (no WMMA / MFMA): CONV_CG
// input channels per group and `chunks` x CONV_CG output channels. Each thread computes one output
// position x one chunk of CONV_CG output channels in fp32 registers, so each input value it loads
// feeds CONV_CG FMAs. A (group, chunk) pair is a virtual group v: its weights and outputs are the
// v-th CONV_CG-channel slices, its inputs those of group v / chunks.
// The kernel is 3D; 2D problems run with depth 1 and 1D problems as 2D with height 1. Filter,
// stride, dilation and padding are launch arguments.
//
// A 256-thread workgroup covers `gt` consecutive virtual groups (a launch argument) x 256 / gt
// output positions, and stages their weights in LDS as fp32, interleaved:
// weight i of local group l sits at ws[i * gt + l], so the different groups a wave reads at once
// fall in different banks. Threads map to (group, position) so that the loads coalesce:
//   channels-last:  group fastest (neighbouring threads read neighbouring channel slices of one
//                   position)
//   channels-first: position fastest (neighbouring threads read neighbouring positions of one
//                   channel; a wave stays in one group and its weight reads are broadcasts)
// The launch picks one of three paths, the same for every thread: gt == CONV_GT with a 2-D 3x3
// filter (the LDS offsets and the taps are compile-time constants), gt == CONV_GT with any filter,
// and any gt (a host that cannot fit CONV_GT groups' weights in LDS passes fewer).
// Weights are read in their own layout, so no workspace is needed: channels-last weights are
// K x taps x CONV_CG, channels-first weights K x CONV_CG x taps. Offsets are long long: long is
// 32 bits in HIP device code built on Windows.
//
// Compile-time parameters (one set per UKD):
//   CONV_DTYPE          0 = fp32, 1 = fp16, 2 = bf16
//   CONV_CHANNELS_LAST  0 = NCDHW input / NKDHW output / KCZYX weights, 1 = NDHWC / NDHWK / KZYXC
//   CONV_CG             input channels per group and output channels per chunk, 2 to 15
//   CONV_GT             groups per workgroup the fast paths are built for

#ifndef CONV_DTYPE
#define CONV_DTYPE 0
#endif
#ifndef CONV_CHANNELS_LAST
#define CONV_CHANNELS_LAST 0
#endif
#ifndef CONV_CG
#define CONV_CG 8
#endif
#ifndef CONV_GT
#define CONV_GT 1
#endif

#define BLOCK_SIZE 256
// The weights of gt groups, CONV_CG x taps x CONV_CG each, must fit: the host picks gt so they do.
#define LDS_FLOATS 4096

#if CONV_DTYPE == 0
typedef float data_t;
__device__ static inline float to_float(data_t v)
{
    return v;
}
__device__ static inline data_t from_float(float v)
{
    return v;
}
#elif CONV_DTYPE == 1
typedef _Float16 data_t;
__device__ static inline float to_float(data_t v)
{
    return static_cast<float>(v);
}
__device__ static inline data_t from_float(float v)
{
    return static_cast<data_t>(v);
}
#else
typedef unsigned short data_t;
__device__ static inline float to_float(data_t v)
{
    return __builtin_bit_cast(float, static_cast<unsigned int>(v) << 16);
}
__device__ static inline data_t from_float(float v)
{
    // Round to nearest even; NaN keeps a quiet mantissa bit.
    const unsigned int u = __builtin_bit_cast(unsigned int, v);
    if((u & 0x7fffffffu) > 0x7f800000u)
        return static_cast<data_t>((u >> 16) | 0x40u);
    return static_cast<data_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
#endif

// One launch path: GT_C > 0 fixes gt = GT_C, Y_C / X_C > 0 fix a 2-D Y_C x X_C filter.
template <int GT_C, int Y_C, int X_C>
__device__ static inline void convFwdGrouped(float* __restrict__ ws,
                                             const data_t* __restrict__ x,
                                             const data_t* __restrict__ w,
                                             data_t* __restrict__ y,
                                             int N,
                                             int C,
                                             int Di,
                                             int Hi,
                                             int Wi,
                                             int K,
                                             int Z,
                                             int Y,
                                             int X,
                                             int Do,
                                             int Ho,
                                             int Wo,
                                             int sd,
                                             int sh,
                                             int sw,
                                             int pd,
                                             int ph,
                                             int pw,
                                             int dd,
                                             int dh,
                                             int dw,
                                             int vgroups,
                                             int chunks,
                                             int gtArg)
{
    const int gt = GT_C > 0 ? GT_C : gtArg;
    if(Y_C > 0)
    {
        Z = 1;
        Y = Y_C;
        X = X_C;
    }
    const int taps = Z * Y * X;
    const int perGroup = CONV_CG * taps * CONV_CG;
    const int g0 = static_cast<int>(blockIdx.y) * gt;
    const int gn = min(gt, vgroups - g0);

    // Stage the gn groups' weights: element (k, tap, c) of local group l at
    // ((k * taps + tap) * CONV_CG + c) * gt + l.
    for(int i = static_cast<int>(threadIdx.x); i < gn * perGroup; i += BLOCK_SIZE)
    {
        const int l = i / perGroup;
        const int e = i - l * perGroup;
#if CONV_CHANNELS_LAST
        // KZYXC: e = (k * taps + tap) * CG + c already.
        const int lds = e;
#else
        // KCZYX: e = (k * CG + c) * taps + tap.
        const int k = e / (CONV_CG * taps);
        const int c = (e / taps) % CONV_CG;
        const int tap = e % taps;
        const int lds = (k * taps + tap) * CONV_CG + c;
#endif
        ws[lds * gt + l] = to_float(w[static_cast<long long>(g0) * perGroup + i]);
    }
    __syncthreads();

    const int positionsPerBlock = BLOCK_SIZE / gt;
    const int tid = static_cast<int>(threadIdx.x);
    if(tid >= positionsPerBlock * gt)
        return;
#if CONV_CHANNELS_LAST
    const int gl = tid % gt;
    const int pl = tid / gt;
#else
    const int gl = tid / positionsPerBlock;
    const int pl = tid % positionsPerBlock;
#endif
    if(gl >= gn)
        return;
    const int g = g0 + gl;
    // The host keeps N x Do x Ho x Wo within int, so the position splits in 32 bits.
    const int p = static_cast<int>(blockIdx.x) * positionsPerBlock + pl;
    if(p >= N * Do * Ho * Wo)
        return;
    const int wo = p % Wo;
    const int ho = (p / Wo) % Ho;
    const int dout = (p / Wo / Ho) % Do;
    const int n = p / Wo / Ho / Do;

    const float* wg = ws + gl;
    // LDS distance between output channels k and k + 1 of one group.
    const int kStride = taps * CONV_CG * gt;

    float acc[CONV_CG];
#pragma unroll
    for(int k = 0; k < CONV_CG; ++k)
        acc[k] = 0.f;

    for(int z = 0; z < Z; ++z)
    {
        const int di = dout * sd - pd + z * dd;
        if(di < 0 || di >= Di)
            continue;
        for(int yy = 0; yy < Y; ++yy)
        {
            const int hi = ho * sh - ph + yy * dh;
            if(hi < 0 || hi >= Hi)
                continue;
            for(int xx = 0; xx < X; ++xx)
            {
                const int wi = wo * sw - pw + xx * dw;
                if(wi < 0 || wi >= Wi)
                    continue;
                const long long spatialIn = (static_cast<long long>(di) * Hi + hi) * Wi + wi;
                float xv[CONV_CG];
#if CONV_CHANNELS_LAST
                const data_t* xp = x + (static_cast<long long>(n) * Di * Hi * Wi + spatialIn) * C
                                   + (g / chunks) * CONV_CG;
#pragma unroll
                for(int c = 0; c < CONV_CG; ++c)
                    xv[c] = to_float(xp[c]);
#else
                const long long dhw = static_cast<long long>(Di) * Hi * Wi;
                const data_t* xp = x
                                   + (static_cast<long long>(n) * C + (g / chunks) * CONV_CG) * dhw
                                   + spatialIn;
#pragma unroll
                for(int c = 0; c < CONV_CG; ++c)
                    xv[c] = to_float(xp[c * dhw]);
#endif
                const float* wt = wg + ((z * Y + yy) * X + xx) * CONV_CG * gt;
#pragma unroll
                for(int k = 0; k < CONV_CG; ++k)
#pragma unroll
                    for(int c = 0; c < CONV_CG; ++c)
                        acc[k] = __builtin_fmaf(xv[c], wt[k * kStride + c * gt], acc[k]);
            }
        }
    }

    const long long spatialOut = (static_cast<long long>(dout) * Ho + ho) * Wo + wo;
#if CONV_CHANNELS_LAST
    data_t* yp = y + (static_cast<long long>(n) * Do * Ho * Wo + spatialOut) * K + g * CONV_CG;
#pragma unroll
    for(int k = 0; k < CONV_CG; ++k)
    {
        float v = acc[k];
#if CONV_DTYPE == 1 && CONV_CG >= 5 && CONV_CG <= 7
        // An empty asm keeps the SLP vectorizer from merging these fp16 stores: on 5 to 7 of
        // them it emits an f32 constant the AMDGPU backend cannot select (TheRock clang 24).
        asm("" : "+v"(v));
#endif
        yp[k] = from_float(v);
    }
#else
    const long long odhw = static_cast<long long>(Do) * Ho * Wo;
    data_t* yp = y + (static_cast<long long>(n) * K + g * CONV_CG) * odhw + spatialOut;
#pragma unroll
    for(int k = 0; k < CONV_CG; ++k)
        yp[k * odhw] = from_float(acc[k]);
#endif
}

extern "C" __global__ void __launch_bounds__(BLOCK_SIZE)
    ConvFwdGrouped(const data_t* __restrict__ x,
                   const data_t* __restrict__ w,
                   data_t* __restrict__ y,
                   int N,
                   int C,
                   int Di,
                   int Hi,
                   int Wi,
                   int K,
                   int Z,
                   int Y,
                   int X,
                   int Do,
                   int Ho,
                   int Wo,
                   int sd,
                   int sh,
                   int sw,
                   int pd,
                   int ph,
                   int pw,
                   int dd,
                   int dh,
                   int dw,
                   int vgroups,
                   int chunks,
                   int gt)
{
    __shared__ float ws[LDS_FLOATS];
    if(gt == CONV_GT && Z == 1 && Y == 3 && X == 3)
        convFwdGrouped<CONV_GT, 3, 3>(ws,
                                      x,
                                      w,
                                      y,
                                      N,
                                      C,
                                      Di,
                                      Hi,
                                      Wi,
                                      K,
                                      Z,
                                      Y,
                                      X,
                                      Do,
                                      Ho,
                                      Wo,
                                      sd,
                                      sh,
                                      sw,
                                      pd,
                                      ph,
                                      pw,
                                      dd,
                                      dh,
                                      dw,
                                      vgroups,
                                      chunks,
                                      gt);
    else if(gt == CONV_GT)
        convFwdGrouped<CONV_GT, 0, 0>(ws,
                                      x,
                                      w,
                                      y,
                                      N,
                                      C,
                                      Di,
                                      Hi,
                                      Wi,
                                      K,
                                      Z,
                                      Y,
                                      X,
                                      Do,
                                      Ho,
                                      Wo,
                                      sd,
                                      sh,
                                      sw,
                                      pd,
                                      ph,
                                      pw,
                                      dd,
                                      dh,
                                      dw,
                                      vgroups,
                                      chunks,
                                      gt);
    else
        convFwdGrouped<0, 0, 0>(ws,
                                x,
                                w,
                                y,
                                N,
                                C,
                                Di,
                                Hi,
                                Wi,
                                K,
                                Z,
                                Y,
                                X,
                                Do,
                                Ho,
                                Wo,
                                sd,
                                sh,
                                sw,
                                pd,
                                ph,
                                pw,
                                dd,
                                dh,
                                dw,
                                vgroups,
                                chunks,
                                gt);
}
