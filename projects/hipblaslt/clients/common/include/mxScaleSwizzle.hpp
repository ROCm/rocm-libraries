// Copyright Advanced Micro Devices, Inc., or its affiliates.
// SPDX-License-Identifier: MIT

#ifndef HIPBLASLT_MX_SCALE_SWIZZLE_HPP
#define HIPBLASLT_MX_SCALE_SWIZZLE_HPP

#include <cstdint>

// The one definition of the K block order of the gfx950 32x32 A scale
// (HIPBLASLT_MATMUL_MATRIX_SCALE_BLK32x32_UE8M0_EXT in hipblaslt.h), shared by the hipBLASLt and
// TensileLite clients. The kernel read is SubtileScaleEmit.emitScaleDsRead in TensileLite.
//
// Byte position of K block kb in the 32x32 A scale: within each group of 8 K blocks the order is
// [S0,S4,S1,S5,S2,S6,S3,S7], so one lane group reads the scales of its two MFMA K steps (K blocks
// c and 4 + c) as the adjacent bytes 2c and 2c + 1 with one ds_read_u16.
constexpr int64_t mxScale32x32SwizzledKb(int64_t kb)
{
    return (kb & ~int64_t(7)) + 2 * (kb % 4) + (kb % 8) / 4;
}

#endif // HIPBLASLT_MX_SCALE_SWIZZLE_HPP
