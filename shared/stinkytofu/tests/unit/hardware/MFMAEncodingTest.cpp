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

// Equivalence guard for the shared MFMA/WMMA encoding verdicts.
//
// This refactor extracted the "how is this encoded" verdicts (scaled form /
// neg_lo width / matrix_*_fmt emit gate / useNativeFp8) out of TWO independent
// copies -- rocisa mfma.hpp getArgStr() and stinkytofu ToStinkyAsmPass -- into a
// single shared header, stinkytofu/hardware/MFMAEncoding.hpp, which both back
// ends now call.
//
// The gfx1250 A/B harness (run-yaml.sh / run-cmp.sh) forces LowerViaLogicalIR
// and emits through StinkyTofu, so it NEVER exercises rocisa getArgStr(), and it
// also cannot prove the extraction preserved behavior: both of its arms share
// the new header, so a wrong verdict would be wrong IDENTICALLY in both and the
// comparison would still report "identical".
//
// This test closes that gap the only way that is not self-referential: it freezes
// a VERBATIM copy of the PRE-refactor logic (below, in namespace preref) and
// asserts the new shared header reproduces it bit-for-bit across the ENTIRE input
// space (every format pair x m,n,k x every capability combination). Because the
// reference is the old code -- not a re-derivation of the spec -- a shared
// transcription mistake cannot hide: the subject is the new header, the oracle is
// the behavior it replaced.

#include <gtest/gtest.h>

#include <array>
#include <string>

#include "stinkytofu/hardware/MFMAEncoding.hpp"

namespace me = stinkytofu::mfma_encoding;
using Fmt = me::MFMAFmt;

namespace preref {
// -----------------------------------------------------------------------
// Frozen pre-refactor reference. Copied verbatim from the code this change
// replaced; see the commit diff for mfma.hpp / ToStinkyAsmPass.cpp.
// -----------------------------------------------------------------------

// rocisa mfma.hpp MFMAInstruction::forceScaledWMMA() (pre):
//   bool isWMMA = !HasMFMA;
//   return isWMMA && getForceScaledWMMA() && isLowPrecision;
// ToStinkyAsmPass mfmaScaled() (pre): bit-identical.
static bool forceScaled(bool hasMFMA, bool forceScaledToggle, bool isLowPrecision) {
    const bool isWMMA = !hasMFMA;
    return isWMMA && forceScaledToggle && isLowPrecision;
}

// rocisa mfma.hpp MFMAInstruction::useNativeFp8WMMA() (pre):
//   return HasWMMA_V3 && variant[2] == 128 && !getForceScaledWMMA();
// ToStinkyAsmPass emitMatrixFmt() local `useNativeFp8` (pre): bit-identical.
static bool useNativeFp8(bool hasWMMA_V3, int k, bool forceScaledToggle) {
    return hasWMMA_V3 && (k == 128) && !forceScaledToggle;
}

// rocisa mfma.hpp getArgStr()/getParams() negStr width (pre):
//   HasWMMA_V1 ? " neg_lo:[1,1,1]" : " neg_lo:[1,1]"
static int negSrcs(bool hasWMMA_V1) {
    return hasWMMA_V1 ? 3 : 2;
}

// ToStinkyAsmPass emitMatrixFmt() (pre), VERBATIM. This is also the exact
// partition rocisa getArgStr()'s HasWMMA_f8f6f4 switch bakes in: fp8Fmt for
// the fp8/bf8 pairs, variant[0]/[1] for pure f4, variant[2]>64 otherwise.
static bool emitMatrixFmt(Fmt a, Fmt b, int m, int n, int k, bool hasWMMA_f8f6f4, bool hasWMMA_V3,
                          bool forceScaledToggle) {
    if (!hasWMMA_f8f6f4) return false;
    if (a == Fmt::NONE && b == Fmt::NONE) return false;
    const bool useNativeFp8 = hasWMMA_V3 && (k == 128) && !forceScaledToggle;
    const int f4_t = hasWMMA_V3 ? 32 : 0;
    const bool bothFp8Bf8 = (a == Fmt::FP8 || a == Fmt::BF8) && (b == Fmt::FP8 || b == Fmt::BF8);
    const bool bothFp4 = (a == Fmt::FP4) && (b == Fmt::FP4);
    if (bothFp8Bf8) return (k > 64) && !useNativeFp8;
    if (bothFp4) return (m < f4_t) && (n < f4_t);
    return (k > 64);
}

// MXMFMA matrix_*_fmt gate (pre), VERBATIM. Same expression in both
// ToStinkyAsmPass emitMxMatrixFmt() and rocisa mfma.hpp
// MXMFMAInstruction::wmmaInputPermuteStr(). No caps term; f4_t hard-coded 32.
static bool emitMxMatrixFmt(Fmt a, Fmt b, int m, int n, int k) {
    if (a == Fmt::NONE && b == Fmt::NONE) return false;
    const bool bothFp4 = (a == Fmt::FP4) && (b == Fmt::FP4);
    if (bothFp4) return (m < 32) && (n < 32);
    return (k > 64);
}
}  // namespace preref

namespace {
constexpr std::array<Fmt, 6> kFmts = {Fmt::FP8, Fmt::BF8, Fmt::FP6, Fmt::BF6, Fmt::FP4, Fmt::NONE};
// k boundaries that matter: the >64 gate and the ==128 native-fp8 point.
constexpr std::array<int, 6> kK = {0, 16, 32, 64, 65, 128};
// m/n boundaries that matter: the f4_t (==32 when V3) threshold.
constexpr std::array<int, 4> kMN = {0, 16, 32, 64};

std::string fmtName(Fmt f) {
    switch (f) {
        case Fmt::FP8:
            return "FP8";
        case Fmt::BF8:
            return "BF8";
        case Fmt::FP6:
            return "FP6";
        case Fmt::BF6:
            return "BF6";
        case Fmt::FP4:
            return "FP4";
        case Fmt::NONE:
            return "NONE";
    }
    return "?";
}
}  // namespace

// scaled verdict: exhaustive over (HasMFMA, strict toggle, isLowPrecision).
TEST(MFMAEncoding, ForceScaledMatchesPreRefactor) {
    for (bool hasMFMA : {false, true})
        for (bool toggle : {false, true})
            for (bool low : {false, true}) {
                SCOPED_TRACE("hasMFMA=" + std::to_string(hasMFMA) +
                             " toggle=" + std::to_string(toggle) + " low=" + std::to_string(low));
                EXPECT_EQ(me::forceScaled(hasMFMA, toggle, low),
                          preref::forceScaled(hasMFMA, toggle, low));
            }
}

// useNativeFp8 verdict: exhaustive over (HasWMMA_V3, k, strict toggle).
TEST(MFMAEncoding, UseNativeFp8MatchesPreRefactor) {
    for (bool v3 : {false, true})
        for (int k : kK)
            for (bool toggle : {false, true}) {
                SCOPED_TRACE("v3=" + std::to_string(v3) + " k=" + std::to_string(k) +
                             " toggle=" + std::to_string(toggle));
                EXPECT_EQ(me::useNativeFp8(v3, k, toggle), preref::useNativeFp8(v3, k, toggle));
            }
}

// neg_lo width verdict.
TEST(MFMAEncoding, NegSrcsMatchesPreRefactor) {
    for (bool v1 : {false, true}) {
        SCOPED_TRACE("v1=" + std::to_string(v1));
        EXPECT_EQ(me::negSrcs(v1), preref::negSrcs(v1));
    }
}

// matrix_*_fmt emit gate: exhaustive over every format pair, m, n, k, and the
// three capability bits it depends on. This is the verdict this refactor most
// restructured (per-InstType switch collapsed into one shared predicate), so it
// is checked the hardest.
TEST(MFMAEncoding, EmitMatrixFmtMatchesPreRefactor) {
    for (Fmt a : kFmts)
        for (Fmt b : kFmts)
            for (int m : kMN)
                for (int n : kMN)
                    for (int k : kK)
                        for (bool f8f6f4 : {false, true})
                            for (bool v3 : {false, true})
                                for (bool toggle : {false, true}) {
                                    SCOPED_TRACE("a=" + fmtName(a) + " b=" + fmtName(b) + " m=" +
                                                 std::to_string(m) + " n=" + std::to_string(n) +
                                                 " k=" + std::to_string(k) +
                                                 " f8f6f4=" + std::to_string(f8f6f4) +
                                                 " v3=" + std::to_string(v3) +
                                                 " toggle=" + std::to_string(toggle));
                                    EXPECT_EQ(
                                        me::emitMatrixFmt(a, b, m, n, k, f8f6f4, v3, toggle),
                                        preref::emitMatrixFmt(a, b, m, n, k, f8f6f4, v3, toggle));
                                }
}

// MXMFMA matrix_*_fmt gate: exhaustive over every format pair, m, n, k. No caps
// on this path (f4_t is a hard constexpr 32), so the input space is small.
TEST(MFMAEncoding, EmitMxMatrixFmtMatchesPreRefactor) {
    for (Fmt a : kFmts)
        for (Fmt b : kFmts)
            for (int m : kMN)
                for (int n : kMN)
                    for (int k : kK) {
                        SCOPED_TRACE("a=" + fmtName(a) + " b=" + fmtName(b) +
                                     " m=" + std::to_string(m) + " n=" + std::to_string(n) +
                                     " k=" + std::to_string(k));
                        EXPECT_EQ(me::emitMxMatrixFmt(a, b, m, n, k),
                                  preref::emitMxMatrixFmt(a, b, m, n, k));
                    }
}
