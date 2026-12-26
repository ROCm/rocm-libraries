// Copyright © Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#include <hip/hip_runtime.h>
#define K(N) extern "C" __global__ void __launch_bounds__(32) v##N(float* p){ asm volatile("v_mov_b32 v" #N ", 0" ::: "v" #N); p[threadIdx.x]=1.f; }
K(23) K(24) K(31) K(47) K(63) K(64) K(71) K(95) K(96) K(119) K(127) K(143) K(167) K(191) K(192) K(215) K(255)
#define L(B) extern "C" __global__ void __launch_bounds__(32) lds##B(float* p){ __shared__ float s[B/4]; s[threadIdx.x]=p[threadIdx.x]; __syncthreads(); p[threadIdx.x]=s[(threadIdx.x+1)%32]; }
L(4096) L(8192) L(16384) L(32768) L(65536)
