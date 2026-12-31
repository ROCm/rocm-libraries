/* ************************************************************************
 * Copyright (C) 2025-2026 Advanced Micro Devices, Inc.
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
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
 * THE SOFTWARE.
 *
 * ************************************************************************ */
#pragma once

#include <cstdint>
#include <string>

// Single source of truth for MFMA / WMMA encoding verdicts.
//
// The front end (KernelWriter) builds a neutral matmul op; every architecture-
// specific "how is this actually encoded" decision -- which opcode suffix, whether
// the scaled (v_wmma_scale_*) form is used, how wide neg_lo is, whether the
// matrix_*_fmt modifiers are emitted -- is derived HERE from capabilities + the
// neutral operand element formats + the m/n/k variant. Nothing in this header reads
// an ISA version literal; arch enters only through the capability booleans.
//
// Two back ends consume this file, and MUST agree bit-for-bit:
//   * rocisa  instruction/mfma.hpp   -- classic text emit (all non-gfx1250 arches)
//   * stinkytofu ToStinkyAsmPass     -- gfx1250 logical-IR lowering
// It lives under shared/stinkytofu/include because ToStinkyAsmPass (libstinkytofu)
// cannot include rocisa headers (that would invert the library dependency), whereas
// rocisa already links stinkytofu and can include this one.
//
// The header is intentionally self-contained: it carries its own neutral MFMAFmt
// enum rather than including StinkyTofu's MatrixFmt, so pulling it into rocisa does
// not drag the asm-IR modifier headers along. Each back end maps its own format
// vocabulary to MFMAFmt at the call site (a trivial 1:1).
//
// The "decode" step -- rocisa::InstType -> (MFMAFmt, MFMAFmt) -- is deliberately NOT
// here: it needs rocisa's InstType enum, so it stays on the rocisa side as its own
// single source (shared between rocisa mfma.hpp and the rocisa->logical converter).
// So the end state is: decode = 1 copy (rocisa), verdicts = 1 copy (this header).

namespace stinkytofu::mfma_encoding {
// Neutral per-matrix element format. Values mirror StinkyTofu's MatrixFmt so a
// back end that already has a MatrixFmt can map by name; this enum is the shared
// vocabulary so the predicates below never touch a back-end-specific type.
enum class MFMAFmt : uint8_t {
    FP8 = 0,
    BF8 = 1,
    FP6 = 2,
    BF6 = 3,
    FP4 = 4,
    NONE = 0xFF,
};

// gfx1250-strict (V0) silicon workaround: low-precision (f8f6f4 / f4) WMMA must use
// the v_wmma_scale_* encoding with scale=0. Gated on a per-build toggle, not on the
// shared ISA (12,5,0), which cannot tell the steppings apart.
//   == rocisa mfma.hpp MFMAInstruction::forceScaledWMMA()
//      (isWMMA(!HasMFMA) && getForceScaledWMMA() && isLowPrecision)
inline bool forceScaled(bool hasMFMA, bool forceScaledToggle, bool isLowPrecision) {
    const bool isWMMA = !hasMFMA;
    return isWMMA && forceScaledToggle && isLowPrecision;
}

// gfx1250 K=128 FP8/BF8 uses the dedicated native opcode instead of f8f6f4; absent on
// V0 (strict), so the strict build keeps the scaled f8f6f4 form.
//   == rocisa mfma.hpp MFMAInstruction::useNativeFp8WMMA()
//      (HasWMMA_V3 && variant[2] == 128 && !getForceScaledWMMA())
inline bool useNativeFp8(bool hasWMMA_V3, int k, bool forceScaledToggle) {
    return hasWMMA_V3 && (k == 128) && !forceScaledToggle;
}

// neg_lo width: V1 emits neg_lo:[1,1,1], everything else neg_lo:[1,1].
//   == rocisa mfma.hpp getArgStr()/getParams() negStr width
inline int negSrcs(bool hasWMMA_V1) {
    return hasWMMA_V1 ? 3 : 2;
}

// Classic (non-f8f6f4) opcode suffix for the pure fp8/bf8 operand pairs. Only the
// four fp8/bf8 combinations have a non-f8f6f4 spelling.
inline const char* classicFp8Suffix(MFMAFmt a, MFMAFmt b) {
    if (a == MFMAFmt::FP8 && b == MFMAFmt::FP8) return "fp8_fp8";
    if (a == MFMAFmt::BF8 && b == MFMAFmt::BF8) return "bf8_bf8";
    if (a == MFMAFmt::FP8 && b == MFMAFmt::BF8) return "fp8_bf8";
    if (a == MFMAFmt::BF8 && b == MFMAFmt::FP8) return "bf8_fp8";
    return "";
}

// Operand suffix for the f8f6f4 family only (the part of rocisa typeConvert that is a
// capability+variant VERDICT, not a plain name map). Reproduces exactly:
//   f8f6f4_k = HasWMMA_V3 ? 128 : 64;   f4_t = HasWMMA_V3 ? 32 : 0;
//   useF8f6f4 = (k >= f8f6f4_k) && !useNativeFp8;
//   fp8/bf8 pair -> useF8f6f4 ? "f8f6f4" : classic name
//   pure f4      -> ((m < f4_t) && (n < f4_t)) ? "f8f6f4" : "f4"
//   f6/bf6 pair and every mixed pair -> "f8f6f4"
// The simple, non-f8f6f4 operand types (f16/bf16/i8/iu8/i32/xf32/f32/f64) are plain
// name maps with no verdict and stay on the back end (they reach here as NONE/NONE
// and the caller must not route them through this function).
inline std::string operandSuffix(MFMAFmt a, MFMAFmt b, int m, int n, int k, bool hasWMMA_V3,
                                 bool forceScaledToggle) {
    const int f8f6f4_k = hasWMMA_V3 ? 128 : 64;
    const int f4_t = hasWMMA_V3 ? 32 : 0;
    const bool nativeFp8 = useNativeFp8(hasWMMA_V3, k, forceScaledToggle);
    const bool useF8f6f4 = (k >= f8f6f4_k) && !nativeFp8;

    const bool bothFp8Bf8 =
        (a == MFMAFmt::FP8 || a == MFMAFmt::BF8) && (b == MFMAFmt::FP8 || b == MFMAFmt::BF8);
    const bool bothFp4 = (a == MFMAFmt::FP4) && (b == MFMAFmt::FP4);

    if (bothFp8Bf8) return useF8f6f4 ? "f8f6f4" : classicFp8Suffix(a, b);
    if (bothFp4) return ((m < f4_t) && (n < f4_t)) ? "f8f6f4" : "f4";
    // f6/bf6 pairs and all mixed pairs.
    return "f8f6f4";
}

// f8f6f4-family WMMA: whether the decoded per-matrix formats are emitted as
// matrix_*_fmt modifiers. Reproduces rocisa getArgStr()'s HasWMMA_f8f6f4 switch gate
// (fp8Fmt for the fp8/bf8 pairs, variant[0]/[1] for pure f4, variant[2]>64 otherwise).
inline bool emitMatrixFmt(MFMAFmt a, MFMAFmt b, int m, int n, int k, bool hasWMMA_f8f6f4,
                          bool hasWMMA_V3, bool forceScaledToggle) {
    if (!hasWMMA_f8f6f4) return false;
    if (a == MFMAFmt::NONE && b == MFMAFmt::NONE) return false;
    const bool nativeFp8 = useNativeFp8(hasWMMA_V3, k, forceScaledToggle);
    const int f4_t = hasWMMA_V3 ? 32 : 0;
    const bool bothFp8Bf8 =
        (a == MFMAFmt::FP8 || a == MFMAFmt::BF8) && (b == MFMAFmt::FP8 || b == MFMAFmt::BF8);
    const bool bothFp4 = (a == MFMAFmt::FP4) && (b == MFMAFmt::FP4);
    if (bothFp8Bf8) return (k > 64) && !nativeFp8;
    if (bothFp4) return (m < f4_t) && (n < f4_t);
    return (k > 64);
}

// MX (scaled) WMMA operand suffix.
//   == rocisa mfma.hpp MXMFMAInstruction::typeConvert()
//      ((m >= 32) || (n >= 32)) && isF4 ? "f4" : "f8f6f4"   (f4_t hard-coded 32)
inline std::string mxOperandSuffix(MFMAFmt a, MFMAFmt b, int m, int n) {
    const bool isF4 = (a == MFMAFmt::FP4) && (b == MFMAFmt::FP4);
    return (((m >= 32) || (n >= 32)) && isF4) ? "f4" : "f8f6f4";
}

// MX (scaled) WMMA: whether the decoded per-matrix formats are emitted. No caps term
// (f4_t is a hard constexpr 32, no useNativeFp8 / HasWMMA_f8f6f4).
//   == rocisa mfma.hpp MXMFMAInstruction::wmmaInputPermuteStr() gate
inline bool emitMxMatrixFmt(MFMAFmt a, MFMAFmt b, int m, int n, int k) {
    if (a == MFMAFmt::NONE && b == MFMAFmt::NONE) return false;
    const bool bothFp4 = (a == MFMAFmt::FP4) && (b == MFMAFmt::FP4);
    if (bothFp4) return (m < 32) && (n < 32);
    return (k > 64);
}

}  // namespace stinkytofu::mfma_encoding
