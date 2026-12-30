/*******************************************************************************
 *
 * MIT License
 *
 * Copyright (C) 2022-2026 Advanced Micro Devices, Inc.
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

#pragma once

#include "auxiliary.hpp"
#include "hipblaslt_ostream.hpp"
#include "hipblaslt_scaling_format.hpp"
#include <cassert>
#include <hipblaslt/hipblaslt.h>
#include <optional>
#include <string>

enum class hipblaslt_initialization
{
    rand_int      = 111,
    trig_float    = 222,
    hpl           = 333,
    special       = 444,
    zero          = 555,
    norm_dist     = 666,
    uniform_01    = 777,
    integer_exact = 888, // A,C in [0,1,2], B ±[0,1,2]; alpha=2, beta 0 or -2; exact when K bounded
    // Near-FP16-max A, paired ±2 along K in B; FP32-math reference is 0 (rocBLAS-style accum probe)
    fp16_accumulator_probe = 889,
    inf                     = 890,
    neg_zero                = 891,
    neg_inf                 = 892,
    nan                     = 893,
    // norm_dist with one element overwritten by +inf, -inf, or quiet NaN; index and special kind are
    // deterministic from the fixed seed (NaN uses canonical quiet_NaN, not RNG).
    norm_dist_one_special = 894,
    // A and C every element +Inf, B every element -Inf: each product is (+Inf)(-Inf) = -Inf, so
    // a kernel that sums the operand signs instead of multiplying them returns NaN.
    inf_neg_inf = 895,
    // Uniform random in [-6.0, 6.0] (full FP4 E2M1 range); ~4% zeros vs ~50% for hpl
    uniform_low_precision  = 999,
    // MAF1.0 data init: A = sin(idx), B and C = cos(idx), idx = i + j * rows + batch * rows * cols
    // of the stored matrix, rounded once from double; block-scaled (MX) operands get every block
    // scale 0.5 with the unscaled codes (value = 0.5 * code), and --scaleA/B 1/2 scales are 0.5
    maf1_0 = 1000,
    // MAF2.0 data init: N(0,1) for the non-scaled types (FP64, FP32, FP16, BF16, FP8); for
    // block-scaled (MX) operands, mxDataGenerator Maf2_0 (E8M0 scales: 2^Binomial, FP4 with UE4M3
    // or UE5M3 scales: N(0.34375, 0.08); data uniform over the encodings); deterministic,
    // mxDataGenerator-style seeding
    maf2_0 = 1001,
    // MAF2.0 X=1 rows: block-scaled (MX) FP8 and FP4 operands get every block scale 1.0 and N(0,1)
    // data rounded to the element type; other operands are filled as maf2_0
    maf2_0_unit_scale = 1002,
};

typedef enum class _hipblaslt_activation_type
{
    none    = 0,
    relu    = 1,
    gelu    = 2,
    swish   = 3,
    clamp   = 4,
    sigmoid = 5,
} hipblaslt_activation_type;

typedef enum class _hipblaslt_bias_source
{
    a = 1,
    b = 2,
    d = 3,
} hipblaslt_bias_source;

// The direction hipblaslt-bench checks D for uniformity in.
typedef enum class _hipblaslt_uniform_check
{
    none   = 0,
    row    = 1,
    column = 2,
} hipblaslt_uniform_check;

inline hipDataType scaleDataType(hipblaslt_scaling_format s)
{
    switch(s)
    {
    case hipblaslt_scaling_format::Block_32_UE8M0:
    case hipblaslt_scaling_format::Block_16_UE8M0:
    case hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT:
    case hipblaslt_scaling_format::Block_32x32_UE8M0_EXT:
    case hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT:
    case hipblaslt_scaling_format::Block_128_UE8M0:
        return HIP_R_8F_UE8M0;
    case hipblaslt_scaling_format::Block_32_UE4M3:
    case hipblaslt_scaling_format::Block_16_UE4M3:
        return HIP_R_8F_E4M3;
    case hipblaslt_scaling_format::Block_32_UE5M3:
    case hipblaslt_scaling_format::Block_16_UE5M3:
        return static_cast<hipDataType>(HIP_R_8F_E5M3_EXT);
    default:
        return HIP_R_8F_UE8M0;
    }
}

// Short MX scale element-format token for test names ("UE8M0"/"UE4M3"/"UE5M3").
// Pairs with blockSize() to build a self-describing "_SAMX_<block>_<fmt>" test-name suffix.
inline const char* mxScaleFormatName(hipblaslt_scaling_format s)
{
    switch(s)
    {
    case hipblaslt_scaling_format::Block_32_UE8M0:
    case hipblaslt_scaling_format::Block_16_UE8M0:
    case hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT:
    case hipblaslt_scaling_format::Block_32x32_UE8M0_EXT:
    case hipblaslt_scaling_format::Block_128_UE8M0:
        return "UE8M0";
    case hipblaslt_scaling_format::Block_32_UE4M3:
    case hipblaslt_scaling_format::Block_16_UE4M3:
        return "UE4M3";
    case hipblaslt_scaling_format::Block_32_UE5M3:
    case hipblaslt_scaling_format::Block_16_UE5M3:
        return "UE5M3";
    default:
        return "UNKNOWN";
    }
}

// w4a16 group scaling. Not part of isBlockScaling(), which selects the MX generator and layouts.

// K-group size of a w4a16 scale mode, or 0 when `s` is not one.
inline int w4a16GroupSize(hipblaslt_scaling_format s)
{
    switch(s)
    {
    case hipblaslt_scaling_format::Block_32_BF16:
    case hipblaslt_scaling_format::Block_32_BF16_ZP:
    case hipblaslt_scaling_format::Block_32_F16:
    case hipblaslt_scaling_format::Block_32_F16_ZP:
        return 32;
    case hipblaslt_scaling_format::Block_64_BF16:
    case hipblaslt_scaling_format::Block_64_BF16_ZP:
    case hipblaslt_scaling_format::Block_64_F16:
    case hipblaslt_scaling_format::Block_64_F16_ZP:
        return 64;
    case hipblaslt_scaling_format::Block_128_BF16:
    case hipblaslt_scaling_format::Block_128_BF16_ZP:
    case hipblaslt_scaling_format::Block_128_F16:
    case hipblaslt_scaling_format::Block_128_F16_ZP:
        return 128;
    default:
        return 0;
    }
}

inline bool isW4A16Scaling(hipblaslt_scaling_format s)
{
    return w4a16GroupSize(s) != 0;
}

// True for the asymmetric modes, whose scale allocation carries a packed int4
// zero-point region after the scales.
inline bool isW4A16ZeroPoint(hipblaslt_scaling_format s)
{
    switch(s)
    {
    case hipblaslt_scaling_format::Block_32_BF16_ZP:
    case hipblaslt_scaling_format::Block_64_BF16_ZP:
    case hipblaslt_scaling_format::Block_128_BF16_ZP:
    case hipblaslt_scaling_format::Block_32_F16_ZP:
    case hipblaslt_scaling_format::Block_64_F16_ZP:
    case hipblaslt_scaling_format::Block_128_F16_ZP:
        return true;
    default:
        return false;
    }
}

inline bool isBlockScaling(hipblaslt_scaling_format s)
{
    switch(s)
    {
    case hipblaslt_scaling_format::Block_32_UE8M0:
    case hipblaslt_scaling_format::Block_16_UE8M0:
    case hipblaslt_scaling_format::Block_32_UE4M3:
    case hipblaslt_scaling_format::Block_16_UE4M3:
    case hipblaslt_scaling_format::Block_32_UE5M3:
    case hipblaslt_scaling_format::Block_16_UE5M3:
    case hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT:
    case hipblaslt_scaling_format::Block_32x32_UE8M0_EXT:
    case hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT:
    case hipblaslt_scaling_format::Block_128_UE8M0:
        return true;
    default:
        return false;
    }
}

inline int blockSize(hipblaslt_scaling_format s)
{
    switch(s)
    {
    case hipblaslt_scaling_format::Block_32_UE8M0:
    case hipblaslt_scaling_format::Block_32_UE4M3:
    case hipblaslt_scaling_format::Block_32_UE5M3:
    case hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT:
    case hipblaslt_scaling_format::Block_32x32_UE8M0_EXT:
    case hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT:
        return 32;
    case hipblaslt_scaling_format::Block_16_UE8M0:
    case hipblaslt_scaling_format::Block_16_UE4M3:
    case hipblaslt_scaling_format::Block_16_UE5M3:
        return 16;
    case hipblaslt_scaling_format::Block_128_UE8M0:
        return 128;
    default:
        return 1;
    }
}

// Compute scale buffer size with padding for block-scaled MX formats.
// dataRow, dataCol are the raw data matrix dimensions (A_row/A_col or B_row/B_col).
// Scale dimensions are padded to ensure kernels that process data in 32-element (M/N)
// or 256-element (K) blocks always have valid scale entries:
//   scaleRows = ceil(dataRow / blockSize) rounded up to multiple of 8
//   scaleCols = dataCol rounded up to multiple of 32
// When pre-swizzle is active, additional layout requirements may apply but are
// already satisfied by the rounding above.
inline size_t scaleBufferSize(int64_t dataRow, int64_t dataCol, hipblaslt_scaling_format s)
{
    auto   bs        = blockSize(s);
    size_t scaleRows = ((dataRow + bs - 1) / bs + 7) / 8 * 8;
    size_t scaleCols = ((dataCol + 31) / 32) * 32;

    return scaleRows * scaleCols;
}

// Scale entries per batch, before multiplying by the batch count. kAlongRows
// identifies the reduction dimension in the raw matrix (transposed A or normal B).
// Dimensions must be nonnegative and s must be a block-scaling format. The
// preswizzled format always stores K blocks by M or N with gfx950 padding, in
// either orientation. The rocRoller path requires the TN layout: kAlongRows must
// be true (transA=T or transB=N). The alternate layout supports either orientation.
// The 32x32 A format is a dense ceil(M/32) by K-block byte matrix, K blocks padded to a multiple
// of 8; it needs the TN layout and never depends on rocRoller.
inline size_t blockScaleBufferSize(int64_t                  dataRow,
                                   int64_t                  dataCol,
                                   hipblaslt_scaling_format s,
                                   bool                     kAlongRows,
                                   bool                     mxUseRocroller)
{
    if(s == hipblaslt_scaling_format::Block_32x32_UE8M0_EXT)
    {
        assert(kAlongRows && "the 32x32 scales require K along the rows");
        int64_t const mBlocks = (dataCol + 31) / 32;
        int64_t const kBlocks = (dataRow + 31) / 32;
        return static_cast<size_t>(mBlocks * ((kBlocks + 7) / 8 * 8));
    }

    if(s == hipblaslt_scaling_format::Block_32_UE8M0_32_8_EXT)
        return kAlongRows ? scaleBufferSize(dataRow, dataCol, s)
                          : scaleBufferSize(dataCol, dataRow, s);

    // Whole 128-row by 4-K-block tiles.
    if(s == hipblaslt_scaling_format::Block_32_UE8M0_128_4_EXT)
    {
        size_t const kBlocks = ((kAlongRows ? dataRow : dataCol) + 127) / 128 * 4;
        size_t const mnDim   = ((kAlongRows ? dataCol : dataRow) + 127) / 128 * 128;
        return kBlocks * mnDim;
    }

    if(mxUseRocroller)
    {
        assert(kAlongRows && "rocRoller scales require K along the rows");
        return scaleBufferSize(dataRow, dataCol, s);
    }

    // A partial trailing K block has its own scale. The gfx1250 swizzle groups 128 / block K
    // blocks per M or N element in either orientation, so K blocks are padded to that.
    size_t const bs      = blockSize(s);
    size_t const dimk    = 128 / bs;
    size_t const kDim    = ((kAlongRows ? dataRow : dataCol) + bs - 1) / bs;
    size_t const mnDim   = kAlongRows ? dataCol : dataRow;
    size_t const paddedK = (kDim + dimk - 1) / dimk * dimk;
    return mnDim * paddedK;
}

inline hipblaslt_internal_ostream& operator<<(hipblaslt_internal_ostream& os,
                                              hipblaslt_activation_type   act)
{
    switch(act)
    {
    case hipblaslt_activation_type::none:
        os << "none";
        break;
    case hipblaslt_activation_type::relu:
        os << "relu";
        break;
    case hipblaslt_activation_type::gelu:
        os << "gelu";
        break;
    case hipblaslt_activation_type::swish:
        os << "swish";
        break;
    case hipblaslt_activation_type::clamp:
        os << "clamp";
        break;
    case hipblaslt_activation_type::sigmoid:
        os << "sigmoid";
        break;
    }
    return os;
}
inline hipblaslt_internal_ostream& operator<<(hipblaslt_internal_ostream& os,
                                              hipblaslt_bias_source       bias)
{
    switch(bias)
    {
    case hipblaslt_bias_source::a:
        os << "a";
        break;
    case hipblaslt_bias_source::b:
        os << "b";
        break;
    case hipblaslt_bias_source::d:
        os << "d";
        break;
    }
    return os;
}

inline hipblaslt_internal_ostream& operator<<(hipblaslt_internal_ostream& os,
                                              hipblaslt_uniform_check     check)
{
    switch(check)
    {
    case hipblaslt_uniform_check::none:
        os << "none";
        break;
    case hipblaslt_uniform_check::row:
        os << "row";
        break;
    case hipblaslt_uniform_check::column:
        os << "column";
        break;
    }
    return os;
}

// The MAF inits define GEMM A/B/C data (block-scaled operands included), so only the GEMM clients
// (hipblaslt-bench, hipblaslt-test) support them; the other clients reject them.
constexpr bool hipblaslt_initialization_is_gemm_only(hipblaslt_initialization init)
{
    return init == hipblaslt_initialization::maf1_0 || init == hipblaslt_initialization::maf2_0
           || init == hipblaslt_initialization::maf2_0_unit_scale;
}

constexpr auto hipblaslt_initialization2string(hipblaslt_initialization init)
{
    switch(init)
    {
    case hipblaslt_initialization::rand_int:
        return "rand_int";
    case hipblaslt_initialization::trig_float:
        return "trig_float";
    case hipblaslt_initialization::hpl:
        return "hpl";
    case hipblaslt_initialization::special:
        return "special";
    case hipblaslt_initialization::zero:
        return "zero";
    case hipblaslt_initialization::norm_dist:
        return "norm_dist";
    case hipblaslt_initialization::uniform_01:
        return "uniform_01";
    case hipblaslt_initialization::integer_exact:
        return "integer_exact";
    case hipblaslt_initialization::fp16_accumulator_probe:
        return "fp16_accumulator_probe";
    case hipblaslt_initialization::inf:
        return "inf";
    case hipblaslt_initialization::neg_zero:
        return "neg_zero";
    case hipblaslt_initialization::neg_inf:
        return "neg_inf";
    case hipblaslt_initialization::nan:
        return "nan";
    case hipblaslt_initialization::norm_dist_one_special:
        return "norm_dist_one_special";
    case hipblaslt_initialization::inf_neg_inf:
        return "inf_neg_inf";
    case hipblaslt_initialization::uniform_low_precision:
        return "uniform_low_precision";
    case hipblaslt_initialization::maf1_0:
        return "maf1_0";
    case hipblaslt_initialization::maf2_0:
        return "maf2_0";
    case hipblaslt_initialization::maf2_0_unit_scale:
        return "maf2_0_unit_scale";
    }
    return "invalid";
}

inline hipblaslt_internal_ostream& operator<<(hipblaslt_internal_ostream& os,
                                              hipblaslt_initialization    init)
{
    return os << hipblaslt_initialization2string(init);
}

// clang-format off
// Returns std::nullopt for an unrecognized string rather than a silent invalid
// enum value, so callers must handle the bad-input case explicitly. Non-throwing
// (only string comparisons), hence noexcept. See PR #6514 review observation #3
// (davidd-amd) / AIHPBLAS-3551.
inline std::optional<hipblaslt_initialization>
    string2hipblaslt_initialization(const std::string& value) noexcept
{
    return
        value == "rand_int"   ? hipblaslt_initialization::rand_int   :
        value == "trig_float" ? hipblaslt_initialization::trig_float :
        value == "hpl"        ? hipblaslt_initialization::hpl        :
        value == "special"    ? hipblaslt_initialization::special    :
        value == "zero"       ? hipblaslt_initialization::zero       :
        value == "norm_dist"  ? hipblaslt_initialization::norm_dist  :
        value == "uniform_01" ? hipblaslt_initialization::uniform_01 :
        value == "integer_exact" ? hipblaslt_initialization::integer_exact :
        value == "fp16_accumulator_probe" ? hipblaslt_initialization::fp16_accumulator_probe :
        value == "inf"        ? hipblaslt_initialization::inf        :
        value == "neg_zero"   ? hipblaslt_initialization::neg_zero   :
        value == "neg_inf"    ? hipblaslt_initialization::neg_inf    :
        value == "nan"        ? hipblaslt_initialization::nan        :
        value == "norm_dist_one_special" ? hipblaslt_initialization::norm_dist_one_special :
        value == "inf_neg_inf" ? hipblaslt_initialization::inf_neg_inf :
        value == "uniform_low_precision" ? hipblaslt_initialization::uniform_low_precision :
        value == "maf1_0"     ? hipblaslt_initialization::maf1_0     :
        value == "maf2_0"     ? hipblaslt_initialization::maf2_0     :
        value == "maf2_0_unit_scale" ? hipblaslt_initialization::maf2_0_unit_scale :
        std::optional<hipblaslt_initialization>{};
}
// clang-format on
inline const hipblaslt_activation_type string_to_hipblaslt_activation_type(const std::string& value)
{
    return value == "none"      ? hipblaslt_activation_type::none
           : value == "gelu"    ? hipblaslt_activation_type::gelu
           : value == "relu"    ? hipblaslt_activation_type::relu
           : value == "swish"   ? hipblaslt_activation_type::swish
           : value == "clamp"   ? hipblaslt_activation_type::clamp
           : value == "sigmoid" ? hipblaslt_activation_type::sigmoid
                                : static_cast<hipblaslt_activation_type>(-1);
}

inline const hipblaslt_bias_source string_to_hipblaslt_bias_source(const std::string& value)
{
    return value == "a"   ? hipblaslt_bias_source::a
           : value == "b" ? hipblaslt_bias_source::b
           : value == "d" ? hipblaslt_bias_source::d
                          : static_cast<hipblaslt_bias_source>(0);
}

// -1 for an unknown string, since none is 0.
inline hipblaslt_uniform_check string_to_hipblaslt_uniform_check(const std::string& value)
{
    return value == "none"     ? hipblaslt_uniform_check::none
           : value == "row"    ? hipblaslt_uniform_check::row
           : value == "column" ? hipblaslt_uniform_check::column
                               : static_cast<hipblaslt_uniform_check>(-1);
}

// Convert hipblaslt_activation_type to string
inline const char* hipblaslt_activation_type_to_string(hipblaslt_activation_type type)
{
    switch(type)
    {
    case hipblaslt_activation_type::gelu:
        return "gelu";
    case hipblaslt_activation_type::relu:
        return "relu";
    case hipblaslt_activation_type::swish:
        return "swish";
    case hipblaslt_activation_type::clamp:
        return "clamp";
    case hipblaslt_activation_type::sigmoid:
        return "sigmoid";
    case hipblaslt_activation_type::none:
        return "none";
    default:
        return "invalid";
    }
}

// Convert hipblaslt_bias_source to string
inline const char* hipblaslt_bias_source_to_string(hipblaslt_bias_source type)
{
    switch(type)
    {
    case hipblaslt_bias_source::a:
        return "a";
    case hipblaslt_bias_source::b:
        return "b";
    case hipblaslt_bias_source::d:
        return "d";
    default:
        return "invalid";
    }
}
