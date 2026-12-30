/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2021-2025 Advanced Micro Devices, Inc. All rights reserved.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 *******************************************************************************/
#ifndef ROCWMMA_CONFIG_HPP
#define ROCWMMA_CONFIG_HPP

///
/// Architecture support
/// Guaranteed symbols:
/// ROCWMMA_DEVICE_COMPILE
/// ROCWMMA_ARCH_GFX908
/// ROCWMMA_ARCH_GFX90a
/// ROCWMMA_ARCH_GFX942
/// ROCWMMA_ARCH_GFX950
/// ROCWMMA_ARCH_GFX1100
/// ROCWMMA_ARCH_GFX1101
/// ROCWMMA_ARCH_GFX1102
/// ROCWMMA_ARCH_GFX1103
/// ROCWMMA_ARCH_GFX1150
/// ROCWMMA_ARCH_GFX1151
/// ROCWMMA_ARCH_GFX1152
/// ROCWMMA_ARCH_GFX1153
/// ROCWMMA_ARCH_GFX1170
/// ROCWMMA_ARCH_GFX1171
/// ROCWMMA_ARCH_GFX1200
/// ROCWMMA_ARCH_GFX1201
/// ROCWMMA_ARCH_GFX1250
/// ROCWMMA_ARCH_GFX1251
///
/// IMPORTANT: __gfx908__ and similar macros are exclusively defined during the device
///            compiler pass, and all other macros rely on their definition.
///
///            Device compiler pass: https://rocm.docs.amd.com/projects/HIP/en/latest/user_guide/hip_porting_guide.html#identifying-current-compilation-pass-host-or-device
#if defined(__HIP_DEVICE_COMPILE__) && __HIP_DEVICE_COMPILE__
#define ROCWMMA_DEVICE_COMPILE 1
#else
#define ROCWMMA_DEVICE_COMPILE 0
#endif
#if defined(__gfx908__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX908 __gfx908__
#elif defined(__gfx90a__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX90A __gfx90a__
#elif defined(__gfx942__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX942 __gfx942__
#elif defined(__gfx950__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX950 __gfx950__
#elif defined(__gfx1100__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1100 __gfx1100__
#elif defined(__gfx1101__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1101 __gfx1101__
#elif defined(__gfx1102__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1102 __gfx1102__
#elif defined(__gfx1103__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1103 __gfx1103__
#elif defined(__gfx1150__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1150 __gfx1150__
#elif defined(__gfx1151__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1151 __gfx1151__
#elif defined(__gfx1152__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1152 __gfx1152__
#elif defined(__gfx1153__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1153 __gfx1153__
#elif defined(__gfx1170__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1170 __gfx1170__
#elif defined(__gfx1171__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1171 __gfx1171__
#elif defined(__gfx1200__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1200 __gfx1200__
#elif defined(__gfx1201__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1201 __gfx1201__
#elif defined(__gfx1250__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1250 __gfx1250__
#elif defined(__gfx1250_strict__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1250 __gfx1250_strict__
#elif defined(__gfx1251__) && ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_GFX1251 __gfx1251__
#elif !ROCWMMA_DEVICE_COMPILE
#define ROCWMMA_ARCH_HOST 1
#else
static_assert(0, "Unsupported architecture");
#endif

#if !defined(ROCWMMA_ARCH_GFX908)
#define ROCWMMA_ARCH_GFX908 0
#endif
#if !defined(ROCWMMA_ARCH_GFX90A)
#define ROCWMMA_ARCH_GFX90A 0
#endif
#if !defined(ROCWMMA_ARCH_GFX942)
#define ROCWMMA_ARCH_GFX942 0
#endif
#if !defined(ROCWMMA_ARCH_GFX950)
#define ROCWMMA_ARCH_GFX950 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1100)
#define ROCWMMA_ARCH_GFX1100 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1101)
#define ROCWMMA_ARCH_GFX1101 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1102)
#define ROCWMMA_ARCH_GFX1102 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1103)
#define ROCWMMA_ARCH_GFX1103 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1150)
#define ROCWMMA_ARCH_GFX1150 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1151)
#define ROCWMMA_ARCH_GFX1151 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1152)
#define ROCWMMA_ARCH_GFX1152 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1153)
#define ROCWMMA_ARCH_GFX1153 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1170)
#define ROCWMMA_ARCH_GFX1170 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1171)
#define ROCWMMA_ARCH_GFX1171 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1200)
#define ROCWMMA_ARCH_GFX1200 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1201)
#define ROCWMMA_ARCH_GFX1201 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1250)
#define ROCWMMA_ARCH_GFX1250 0
#endif
#if !defined(ROCWMMA_ARCH_GFX1251)
#define ROCWMMA_ARCH_GFX1251 0
#endif
#if !defined(ROCWMMA_ARCH_HOST)
#define ROCWMMA_ARCH_HOST 0
#endif

///
/// Architecture configuration
/// Guaranteed symbols:
/// ROCWMMA_ARCH_GFX9
/// ROCWMMA_ARCH_GFX11
/// ROCWMMA_ARCH_GFX12
/// ROCWMMA_ARCH_GFX117X
/// ROCWMMA_WAVE64_MODE
/// ROCWMMA_WAVE32_MODE
/// ROCWMMA_BLOCK_DIM_16_SUPPORTED
/// ROCWMMA_BLOCK_DIM_32_SUPPORTED
///
#if ROCWMMA_ARCH_GFX908 || ROCWMMA_ARCH_GFX90A || ROCWMMA_ARCH_GFX942 || ROCWMMA_ARCH_GFX950
#define ROCWMMA_ARCH_GFX9 1
#define ROCWMMA_WAVE64_MODE 1
#define ROCWMMA_BLOCK_DIM_16_SUPPORTED 1
#define ROCWMMA_BLOCK_DIM_32_SUPPORTED 1
#endif

#if ROCWMMA_ARCH_GFX1100 || ROCWMMA_ARCH_GFX1101 || ROCWMMA_ARCH_GFX1102 || ROCWMMA_ARCH_GFX1103 || ROCWMMA_ARCH_GFX1150 || ROCWMMA_ARCH_GFX1151 || ROCWMMA_ARCH_GFX1152 || ROCWMMA_ARCH_GFX1153
#define ROCWMMA_ARCH_GFX11 1
#define ROCWMMA_WAVE32_MODE 1
#define ROCWMMA_BLOCK_DIM_16_SUPPORTED 1
#endif

// gfx1170/1171 use the gfx12-compatible rocWMMA backend, including packed
// WMMA register layouts, wave32 and 16x16 tiles. This grouping describes
// backend compatibility, not hardware generation; individual target IDs remain distinct.
#if ROCWMMA_ARCH_GFX1170 || ROCWMMA_ARCH_GFX1171 || ROCWMMA_ARCH_GFX1200 || ROCWMMA_ARCH_GFX1201 || ROCWMMA_ARCH_GFX1250 || ROCWMMA_ARCH_GFX1251
#define ROCWMMA_ARCH_GFX12 1
#define ROCWMMA_WAVE32_MODE 1
#define ROCWMMA_BLOCK_DIM_16_SUPPORTED 1
#endif

#if ROCWMMA_ARCH_HOST
#define ROCWMMA_BLOCK_DIM_16_SUPPORTED 1
#define ROCWMMA_BLOCK_DIM_32_SUPPORTED 1
#endif

#if !defined(ROCWMMA_ARCH_GFX9)
#define ROCWMMA_ARCH_GFX9 0
#endif
#if !defined(ROCWMMA_ARCH_GFX11)
#define ROCWMMA_ARCH_GFX11 0
#endif
#if !defined(ROCWMMA_ARCH_GFX12)
#define ROCWMMA_ARCH_GFX12 0
#endif
#if !defined(ROCWMMA_WAVE64_MODE)
#define ROCWMMA_WAVE64_MODE 0
#endif
#if !defined(ROCWMMA_WAVE32_MODE)
#define ROCWMMA_WAVE32_MODE 0
#endif
#if !defined(ROCWMMA_BLOCK_DIM_16_SUPPORTED)
#define ROCWMMA_BLOCK_DIM_16_SUPPORTED 0
#endif
#if !defined(ROCWMMA_BLOCK_DIM_32_SUPPORTED)
#define ROCWMMA_BLOCK_DIM_32_SUPPORTED 0
#endif

#define ROCWMMA_ARCH_GFX117X (ROCWMMA_ARCH_GFX1170 || ROCWMMA_ARCH_GFX1171)

#if defined(NDEBUG)
#define ROCWMMA_UNSUPPORTED_IMPL(MSG)
#else
#define ROCWMMA_UNSUPPORTED_IMPL(MSG) __attribute__((deprecated(MSG)))
#endif

// Opt-in run-time checks of rocWMMA usage in device code, for example that a kernel using
// a cooperative fragment scheduler is launched with the thread-block size given to the
// scheduler. Define ROCWMMA_DEVICE_ASSERTS as 1 to enable them. They are off by default
// because they add code to every cooperative load and store. The checks use assert, so
// they also need NDEBUG to be undefined, and they are not available with hipRTC.
#if !defined(ROCWMMA_DEVICE_ASSERTS)
#define ROCWMMA_DEVICE_ASSERTS 0
#endif // !defined(ROCWMMA_DEVICE_ASSERTS)

#if defined(HIP_NO_HALF)
#define ROCWMMA_NO_HALF 1
#else
#define ROCWMMA_NO_HALF 0
#endif // HIP_NO_HALF

// A register layout transform without a transform path fails to compile. Defining
// ROCWMMA_ALLOW_UNSUPPORTED_LAYOUT_TRANSFORM restores the previous behavior of returning the
// input unchanged, e.g., for kernels that are compiled for every target but only run on
// targets that support them.
#if defined(ROCWMMA_ALLOW_UNSUPPORTED_LAYOUT_TRANSFORM)
#define ROCWMMA_UNSUPPORTED_LAYOUT_TRANSFORM_PASSTHROUGH 1
#else
#define ROCWMMA_UNSUPPORTED_LAYOUT_TRANSFORM_PASSTHROUGH 0
#endif // ROCWMMA_ALLOW_UNSUPPORTED_LAYOUT_TRANSFORM

// mma_sync fails to compile if the target supports the operand types but has no mma
// instruction for the fragment size. Defining ROCWMMA_ALLOW_UNSUPPORTED_MMA restores the
// previous behavior of leaving the accumulator unchanged, e.g., for kernels that are compiled
// for every target but only run on targets that support them.
#if defined(ROCWMMA_ALLOW_UNSUPPORTED_MMA)
#define ROCWMMA_UNSUPPORTED_MMA_PASSTHROUGH 1
#else
#define ROCWMMA_UNSUPPORTED_MMA_PASSTHROUGH 0
#endif // ROCWMMA_ALLOW_UNSUPPORTED_MMA

///
/// Sanity checks
///
#if ROCWMMA_ARCH_GFX9
static_assert(!(bool)(ROCWMMA_WAVE32_MODE) && (bool)(ROCWMMA_WAVE64_MODE),
              "rocWMMA supports only wave64 for gfx9 arch");
static_assert((bool)(ROCWMMA_BLOCK_DIM_16_SUPPORTED) && (bool)(ROCWMMA_BLOCK_DIM_32_SUPPORTED),
              "rocWMMA requires block size of 16 and 32 for gfx9 arch");
#endif

#if ROCWMMA_ARCH_GFX11
static_assert((bool)(ROCWMMA_WAVE32_MODE) && !(bool)(ROCWMMA_WAVE64_MODE),
              "rocWMMA supports only wave32 for gfx11 arch");
static_assert((bool)(ROCWMMA_BLOCK_DIM_16_SUPPORTED) && !(bool)(ROCWMMA_BLOCK_DIM_32_SUPPORTED),
              "rocWMMA supports only block size of 16 for gfx11 arch");
#endif

#if ROCWMMA_ARCH_GFX12
static_assert((bool)(ROCWMMA_WAVE32_MODE) && !(bool)(ROCWMMA_WAVE64_MODE),
              "rocWMMA supports only wave32 for gfx12 arch");
static_assert((bool)(ROCWMMA_BLOCK_DIM_16_SUPPORTED) && !(bool)(ROCWMMA_BLOCK_DIM_32_SUPPORTED),
              "rocWMMA supports only block size of 16 for gfx12 arch");
#endif

///
/// Host and Device symbols
///
#define ROCWMMA_DEVICE __device__

#define ROCWMMA_HOST __host__

#define ROCWMMA_HOST_DEVICE ROCWMMA_HOST ROCWMMA_DEVICE

#define ROCWMMA_KERNEL __global__

#define ROCWMMA_INLINE __forceinline__

#if !defined(NDEBUG)
#define ROCWMMA_DEPRECATED \
    [[deprecated("This function is deprecated and will be removed in a future rocWMMA release")]]
#else
#define ROCWMMA_DEPRECATED
#endif // !defined(NDEBUG)

#endif // ROCWMMA_CONFIG_HPP
