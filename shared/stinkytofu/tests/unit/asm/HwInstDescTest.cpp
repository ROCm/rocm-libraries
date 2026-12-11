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

#include <gtest/gtest.h>

#include <cstdint>

#include "stinkytofu/Config/Config.h"
#include "stinkytofu/hardware/ArchHelper.hpp"
#include "stinkytofu/hardware/GfxIsa.hpp"
#include "stinkytofu/ir/asm/StinkyAsmIR.hpp"

using namespace stinkytofu;

class HwInstDescTest : public ::testing::Test {
   protected:
    GfxArchID arch;

    void SetUp() override {
        arch = getGfxArchID(12, 5, 0);
    }

    const HwInstDesc* getDescByMnemonic(const std::string& mnemonic) {
        uint16_t isaOp = getMnemonicToIsaOpcode(mnemonic, arch);
        if (isaOp == GFX::INVALID) return nullptr;
        return getMCIDByIsaOp(isaOp, arch);
    }
};

// getGfxArchID(12, 5, 1) asserts in a build without Gfx1251.
#ifdef STINKYTOFU_ARCH_GFX1251
class HwInstDescGfx1251Test : public ::testing::Test {
   protected:
    GfxArchID arch;

    void SetUp() override {
        arch = getGfxArchID(12, 5, 1);
    }

    const HwInstDesc* getDescByMnemonic1251(const std::string& mnemonic) {
        uint16_t isaOp = getMnemonicToIsaOpcode(mnemonic, arch);
        if (isaOp == GFX::INVALID) return nullptr;
        return getMCIDByIsaOp(isaOp, arch);
    }
};
#endif

// ---------------------------------------------------------------------------
// VOP2: v_add_f32 — basic vector ALU, 32-bit encoding, promotable to VOP3
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, VOP2_VAddF32_Microcode) {
    auto* desc = getDescByMnemonic("v_add_f32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VOP2);
}

TEST_F(HwInstDescTest, VOP2_VAddF32_Unit) {
    auto* desc = getDescByMnemonic("v_add_f32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->unit, ExecUnit::VALU);
}

TEST_F(HwInstDescTest, VOP2_VAddF32_Flags) {
    auto* desc = getDescByMnemonic("v_add_f32");
    ASSERT_NE(desc, nullptr);
    EXPECT_TRUE(desc->has(IF_VALU));
    EXPECT_TRUE(desc->has(IF_Commutative));
    EXPECT_FALSE(desc->has(IF_SALU));
}

TEST_F(HwInstDescTest, VOP2_VAddF32_OperandFields) {
    auto* desc = getDescByMnemonic("v_add_f32");
    ASSERT_NE(desc, nullptr);

    auto fields = desc->operandFields;
    ASSERT_EQ(fields.size(), 3u);

    // D0: {D0, vdst, vgpr, 32}
    EXPECT_TRUE(fields[0].isDest);
    EXPECT_EQ(fields[0].encodeField, EncodeField::vdst);
    EXPECT_EQ(fields[0].fieldType, FieldType::vgpr);
    EXPECT_EQ(fields[0].fieldSizeBits, 32u);

    // S0: {S0, src0, src, 32}
    EXPECT_FALSE(fields[1].isDest);
    EXPECT_EQ(fields[1].encodeField, EncodeField::src0);
    EXPECT_EQ(fields[1].fieldType, FieldType::src);
    EXPECT_EQ(fields[1].fieldSizeBits, 32u);

    // S1: {S1, vsrc1, vgpr, 32}
    EXPECT_FALSE(fields[2].isDest);
    EXPECT_EQ(fields[2].encodeField, EncodeField::vsrc1);
    EXPECT_EQ(fields[2].fieldType, FieldType::vgpr);
    EXPECT_EQ(fields[2].fieldSizeBits, 32u);
}

TEST_F(HwInstDescTest, VOP2_VAddF32_PromotedFormat) {
    auto* desc = getDescByMnemonic("v_add_f32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->promotedFormat, MicrocodeFormat::MC_VOP3);
}

TEST_F(HwInstDescTest, VOP2_VAddF32_PromotedFields) {
    auto* desc = getDescByMnemonic("v_add_f32");
    ASSERT_NE(desc, nullptr);

    auto pf = desc->promotedFields;
    ASSERT_EQ(pf.size(), 3u);

    // In promoted VOP3 encoding, S1 is relaxed from vgpr to src
    EXPECT_EQ(pf[2].encodeField, EncodeField::src1);
    EXPECT_EQ(pf[2].fieldType, FieldType::src);
}

// ---------------------------------------------------------------------------
// VOP3: v_fma_f32 — 64-bit encoding, no promotion
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, VOP3_VFmaF32) {
    auto* desc = getDescByMnemonic("v_fma_f32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VOP3);
    EXPECT_EQ(desc->unit, ExecUnit::VALU);
    EXPECT_TRUE(desc->has(IF_VALU));
    EXPECT_EQ(desc->promotedFormat, MicrocodeFormat::NONE);
}

// VOP3_2SRC_COMMUTATIVE -> VOP3_2SRC -> VOP3: format .encoding must merge full parent chain (64 b).
TEST_F(HwInstDescTest, VOP3_2SrcCommutative_Encoding64Bits) {
    for (const char* m : {"v_add_nc_i32", "v_mul_lo_u32"}) {
        auto* desc = getDescByMnemonic(m);
        ASSERT_NE(desc, nullptr) << m;
        EXPECT_EQ(desc->encoding, 64u) << m;
        EXPECT_TRUE(desc->has(IF_Commutative)) << m;
    }
}

// ---------------------------------------------------------------------------
// SOP2: s_add_u32 — scalar ALU, 32-bit encoding
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, SOP2_SAddU32) {
    auto* desc = getDescByMnemonic("s_add_u32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_SOP2);
    EXPECT_EQ(desc->unit, ExecUnit::SALU);
    EXPECT_TRUE(desc->has(IF_SALU));
    EXPECT_FALSE(desc->has(IF_VALU));

    auto fields = desc->operandFields;
    ASSERT_EQ(fields.size(), 3u);

    // D0: {D0, sdst, sdst, 32}
    EXPECT_TRUE(fields[0].isDest);
    EXPECT_EQ(fields[0].encodeField, EncodeField::sdst);
    EXPECT_EQ(fields[0].fieldType, FieldType::sdst);

    // S0: {S0, ssrc0, ssrc, 32}
    EXPECT_EQ(fields[1].encodeField, EncodeField::ssrc0);
    EXPECT_EQ(fields[1].fieldType, FieldType::ssrc);

    // S1: {S1, ssrc1, ssrc, 32}
    EXPECT_EQ(fields[2].encodeField, EncodeField::ssrc1);
    EXPECT_EQ(fields[2].fieldType, FieldType::ssrc);
}

// ---------------------------------------------------------------------------
// MUBUF_LOAD: buffer_load_b32 — buffer memory, 96-bit encoding
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, MUBUF_BufferLoadB32) {
    auto* desc = getDescByMnemonic("buffer_load_b32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VBUFFER);
    EXPECT_EQ(desc->unit, ExecUnit::BufferMemory);
    EXPECT_TRUE(desc->has(IF_MUBUFLoad));

    auto fields = desc->operandFields;
    ASSERT_EQ(fields.size(), 4u);

    // D0: {D0, vdata, vgpr, 32}
    EXPECT_TRUE(fields[0].isDest);
    EXPECT_EQ(fields[0].encodeField, EncodeField::vdata);
    EXPECT_EQ(fields[0].fieldType, FieldType::vgpr);
    EXPECT_EQ(fields[0].fieldSizeBits, 32u);

    // S1: {S1, rsrc, sreg, 128, RSRC}
    EXPECT_EQ(fields[2].encodeField, EncodeField::rsrc);
    EXPECT_EQ(fields[2].fieldType, FieldType::sreg);
    EXPECT_EQ(fields[2].fieldSizeBits, 128u);
}

// ---------------------------------------------------------------------------
// MUBUF_LOAD per-instruction override: buffer_load_b64 — D0 size 32 -> 64
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, MUBUF_BufferLoadB64_FieldOverride) {
    auto* desc = getDescByMnemonic("buffer_load_b64");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VBUFFER);

    auto fields = desc->operandFields;
    ASSERT_GE(fields.size(), 4u);

    // D0 size overridden from format default (32) to 64
    EXPECT_TRUE(fields[0].isDest);
    EXPECT_EQ(fields[0].encodeField, EncodeField::vdata);
    EXPECT_EQ(fields[0].fieldSizeBits, 64u);

    // S0 unchanged from format
    EXPECT_EQ(fields[1].encodeField, EncodeField::vaddr);
    EXPECT_EQ(fields[1].fieldSizeBits, 32u);
}

// ---------------------------------------------------------------------------
// FLAT_LOAD: flat_load_b32 — global memory, 96-bit encoding
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, FLAT_FlatLoadB32) {
    auto* desc = getDescByMnemonic("flat_load_b32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VFLAT);
    EXPECT_EQ(desc->unit, ExecUnit::GlobalMemory);
    EXPECT_TRUE(desc->has(IF_FLATLoad));
}

// ---------------------------------------------------------------------------
// DS: ds_load_b32 — LDS memory, 64-bit encoding
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, DS_DsLoadB32) {
    auto* desc = getDescByMnemonic("ds_load_b32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VDS);
    EXPECT_EQ(desc->unit, ExecUnit::LDS);
    EXPECT_TRUE(desc->has(IF_DSRead));
}

// ---------------------------------------------------------------------------
// SMEM: s_load_b32 — scalar memory, 64-bit encoding
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, SMRD_SLoadB32) {
    auto* desc = getDescByMnemonic("s_load_b32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_SMEM);
    EXPECT_EQ(desc->unit, ExecUnit::ScalarMemory);
    EXPECT_TRUE(desc->has(IF_SMemLoad));
}

// ---------------------------------------------------------------------------
// WMMA: v_wmma_f32_16x16x16_f16 — matrix unit, VOP3P encoding
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, WMMA_F32_16x16x16_F16) {
    auto* desc = getDescByMnemonic("v_wmma_f32_16x16x16_f16");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VOP3P);
    EXPECT_EQ(desc->unit, ExecUnit::MatrixUnit);
    EXPECT_TRUE(desc->has(IF_WMMA));
    EXPECT_EQ(desc->wmmaQueueDepth, 8);

    auto fields = desc->operandFields;
    ASSERT_GE(fields.size(), 3u);

    // D0: 256-bit destination (8 VGPRs)
    EXPECT_TRUE(fields[0].isDest);
    EXPECT_EQ(fields[0].encodeField, EncodeField::vdst);
    EXPECT_EQ(fields[0].fieldSizeBits, 256u);
}

// ---------------------------------------------------------------------------
// VOP3P packed math: v_pk_*_f32 — must carry IF_VALU from the VOP3P format
// default. These instructions set no per-instruction IF_VALU (only
// IF_Commutative), so the flag comes solely from the format. InsertWaitAluPass
// relies on IF_VALU (isVectorALU/classifyEvent) to stamp packed-math VGPR
// writes on the va_vdst scoreboard; without it the following VMEM consumer
// would get no s_wait_alu.
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, VOP3P_VPkMulF32_IsVALU) {
    auto* desc = getDescByMnemonic("v_pk_mul_f32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VOP3P);
    EXPECT_EQ(desc->unit, ExecUnit::VALU);
    EXPECT_TRUE(desc->has(IF_VALU));
}

TEST_F(HwInstDescTest, VOP3P_VPkAddF32_IsVALU) {
    auto* desc = getDescByMnemonic("v_pk_add_f32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VOP3P);
    EXPECT_TRUE(desc->has(IF_VALU));
}

// ---------------------------------------------------------------------------
// SOPP_BRANCH: s_branch — branch unit, label operand
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, SOPP_SBranch) {
    auto* desc = getDescByMnemonic("s_branch");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_SOPP);
    EXPECT_EQ(desc->unit, ExecUnit::BranchUnit);
    EXPECT_TRUE(desc->has(IF_Branch));

    auto fields = desc->operandFields;
    ASSERT_EQ(fields.size(), 1u);
    EXPECT_EQ(fields[0].encodeField, EncodeField::simm16);
    EXPECT_EQ(fields[0].fieldType, FieldType::label);
}

// S_SWAPPC_B64: call site (LLVM-style IF_Call), not IF_Branch / IF_IndirectBranch.
TEST_F(HwInstDescTest, SOP1_SSwappcB64) {
    auto* desc = getDescByMnemonic("s_swappc_b64");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_SOP1);
    EXPECT_EQ(desc->unit, ExecUnit::SALU);
    EXPECT_TRUE(desc->has(IF_Call));
    EXPECT_TRUE(desc->has(IF_HasSideEffect));
    EXPECT_FALSE(desc->has(IF_Branch));
    EXPECT_FALSE(desc->has(IF_IndirectBranch));
}

// ---------------------------------------------------------------------------
// XDL WMMA: v_wmma_f32_16x16x32_f16
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, WMMA_XDL_F32_16x16x32_F16) {
    auto* desc = getDescByMnemonic("v_wmma_f32_16x16x32_f16");
    ASSERT_NE(desc, nullptr);
    EXPECT_TRUE(desc->has(IF_WMMA));
    EXPECT_TRUE(desc->has(IF_WMMA_XDL));
}

// ---------------------------------------------------------------------------
// Non-XDL WMMA: v_wmma_f32_16x16x4_f32 — FP32 input
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, WMMA_NonXDL_F32_16x16x4_F32) {
    auto* desc = getDescByMnemonic("v_wmma_f32_16x16x4_f32");
    ASSERT_NE(desc, nullptr);
    EXPECT_TRUE(desc->has(IF_WMMA));
    EXPECT_FALSE(desc->has(IF_WMMA_XDL));
}

#ifdef STINKYTOFU_ARCH_GFX1251
// ---------------------------------------------------------------------------
// gfx1251 FP64 WMMA: v_wmma_f64_16x16x4_f64 (not present on gfx1250)
// ---------------------------------------------------------------------------
TEST_F(HwInstDescGfx1251Test, WMMA_F64_16x16x4_F64) {
    auto* desc = getDescByMnemonic1251("v_wmma_f64_16x16x4_f64");
    ASSERT_NE(desc, nullptr);
    EXPECT_TRUE(desc->has(IF_WMMA));
    EXPECT_FALSE(desc->has(IF_WMMA_XDL));
    EXPECT_EQ(desc->wmmaQueueDepth, 8);
    EXPECT_EQ(getMnemonicToIsaOpcode("v_wmma_f64_16x16x4_f64", getGfxArchID(12, 5, 0)),
              GFX::INVALID);
}

// ---------------------------------------------------------------------------
// gfx1251 keeps gfx1250's WMMA queue depths: 8 for WMMA, 5 for scaled WMMA
// ---------------------------------------------------------------------------
TEST_F(HwInstDescGfx1251Test, WMMA_QueueDepthMatchesGfx1250) {
    auto* wmma = getDescByMnemonic1251("v_wmma_f32_16x16x32_bf16");
    ASSERT_NE(wmma, nullptr);
    EXPECT_EQ(wmma->wmmaQueueDepth, 8);
    auto* scaled = getDescByMnemonic1251("v_wmma_scale_f32_16x16x128_f8f6f4");
    ASSERT_NE(scaled, nullptr);
    EXPECT_EQ(scaled->wmmaQueueDepth, 5);
}

// ---------------------------------------------------------------------------
// gfx1251 tensor_store_from_lds is a tensor store, as on gfx1250
// ---------------------------------------------------------------------------
TEST_F(HwInstDescGfx1251Test, TensorStoreFromLds_IsATensorStore) {
    auto* desc = getDescByMnemonic1251("tensor_store_from_lds");
    ASSERT_NE(desc, nullptr);
    EXPECT_TRUE(desc->has(IF_TENSORStoreFromLds));
    EXPECT_FALSE(desc->has(IF_TENSORLoadToLds));
}

// ---------------------------------------------------------------------------
// gfx1251 drops gfx12's SWMMAC like gfx1250 does
// ---------------------------------------------------------------------------
TEST_F(HwInstDescGfx1251Test, SWMMA_Gfx12Only_NotDefined) {
    for (const char* mnemonic :
         {"v_swmmac_bf16_16x16x32_bf16", "v_swmmac_f16_16x16x32_f16", "v_swmmac_f32_16x16x32_bf16",
          "v_swmmac_f32_16x16x32_f16", "v_swmmac_f32_16x16x32_bf8_bf8",
          "v_swmmac_f32_16x16x32_bf8_fp8", "v_swmmac_f32_16x16x32_fp8_bf8",
          "v_swmmac_f32_16x16x32_fp8_fp8", "v_swmmac_i32_16x16x32_iu4", "v_swmmac_i32_16x16x32_iu8",
          "v_swmmac_i32_16x16x64_iu4"}) {
        EXPECT_EQ(getDescByMnemonic1251(mnemonic), nullptr) << mnemonic;
    }
}
#endif

// ---------------------------------------------------------------------------
// Non-XDL WMMA: v_wmma_f32_16x16x16_f16
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, WMMA_NonXDL_F32_16x16x16_F16) {
    auto* desc = getDescByMnemonic("v_wmma_f32_16x16x16_f16");
    ASSERT_NE(desc, nullptr);
    EXPECT_TRUE(desc->has(IF_WMMA));
    EXPECT_FALSE(desc->has(IF_WMMA_XDL));
}

// ---------------------------------------------------------------------------
// XDL SWMMAC: v_swmmac_f32_16x16x64_bf16
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, SWMMA_XDL_F32_16x16x64_BF16) {
    auto* desc = getDescByMnemonic("v_swmmac_f32_16x16x64_bf16");
    ASSERT_NE(desc, nullptr);
    EXPECT_TRUE(desc->has(IF_SWMMA));
    EXPECT_TRUE(desc->has(IF_WMMA_XDL));
    EXPECT_EQ(desc->wmmaQueueDepth, 8);
}

// ---------------------------------------------------------------------------
// gfx12's SWMMAC (16x16x32, and 16x16x64 iu4) executes as an illegal
// instruction on gfx1250, so neither stepping may define it.
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, SWMMA_Gfx12Only_NotDefined) {
    for (const char* name : {"gfx1250", "gfx1250v0"}) {
        const auto* info = ArchHelper::getInstance().getArchInfo(name);
        ASSERT_NE(info, nullptr) << name;
        const auto& map = info->getMnemonicToIsaOpcodeMap();
        for (const char* mnemonic :
             {"v_swmmac_bf16_16x16x32_bf16", "v_swmmac_f16_16x16x32_f16",
              "v_swmmac_f32_16x16x32_bf16", "v_swmmac_f32_16x16x32_f16",
              "v_swmmac_f32_16x16x32_bf8_bf8", "v_swmmac_f32_16x16x32_bf8_fp8",
              "v_swmmac_f32_16x16x32_fp8_bf8", "v_swmmac_f32_16x16x32_fp8_fp8",
              "v_swmmac_i32_16x16x32_iu4", "v_swmmac_i32_16x16x32_iu8",
              "v_swmmac_i32_16x16x64_iu4"}) {
            EXPECT_EQ(map.count(mnemonic), 0u) << name << " " << mnemonic;
        }
    }
}

// ---------------------------------------------------------------------------
// XDL MXWMMA: v_wmma_scale_f32_16x16x128_f8f6f4
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, MXWMMA_XDL_Scale_F32_16x16x128) {
    auto* desc = getDescByMnemonic("v_wmma_scale_f32_16x16x128_f8f6f4");
    ASSERT_NE(desc, nullptr);
    EXPECT_TRUE(desc->has(IF_MXWMMA));
    EXPECT_TRUE(desc->has(IF_WMMA_XDL));
    EXPECT_EQ(desc->wmmaQueueDepth, 5);
}

// ---------------------------------------------------------------------------
// Transcendental 32-bit: v_rcp_f32 — TRANS pipe, not Trans64
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, Trans32_VRcpF32) {
    auto* desc = getDescByMnemonic("v_rcp_f32");
    ASSERT_NE(desc, nullptr);
    EXPECT_TRUE(desc->has(IF_Transcendental));
    EXPECT_FALSE(desc->has(IF_Trans64));
}

// ---------------------------------------------------------------------------
// Transcendental 64-bit: v_rcp_f64 — tracked as VALU, not TRANS pipe
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, Trans64_VRcpF64) {
    auto* desc = getDescByMnemonic("v_rcp_f64");
    ASSERT_NE(desc, nullptr);
    EXPECT_TRUE(desc->has(IF_Transcendental));
    EXPECT_TRUE(desc->has(IF_Trans64));
    // f64 transcendentals classify as TRANS (not DPMACC): TRANS is matched
    // before DPMACC, so they never reach the DPMACC branch.
    EXPECT_FALSE(desc->has(IF_DPMACC));
}

// ---------------------------------------------------------------------------
// DPMACC: double-precision MACC VALU carries IF_DPMACC.
// f64 arithmetic, f64-reading conversions, and f64 compares.
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, DPMACC_F64Arithmetic) {
    for (const char* mn : {"v_add_f64", "v_mul_f64", "v_fma_f64", "v_max_f64", "v_min_f64"}) {
        auto* desc = getDescByMnemonic(mn);
        ASSERT_NE(desc, nullptr) << mn;
        EXPECT_TRUE(desc->has(IF_VALU)) << mn;
        EXPECT_TRUE(desc->has(IF_DPMACC)) << mn;
        EXPECT_FALSE(desc->has(IF_Transcendental)) << mn;
    }
}

TEST_F(HwInstDescTest, DPMACC_F64Convert) {
    // v_cvt_u32_f64 reads f64 -> DPMACC; v_cvt_f64_u32 produces f64 -> not DPMACC.
    auto* toU32 = getDescByMnemonic("v_cvt_u32_f64");
    ASSERT_NE(toU32, nullptr);
    EXPECT_TRUE(toU32->has(IF_DPMACC));

    auto* toF64 = getDescByMnemonic("v_cvt_f64_u32");
    ASSERT_NE(toF64, nullptr);
    EXPECT_FALSE(toF64->has(IF_DPMACC));
}

TEST_F(HwInstDescTest, DPMACC_F64Compare) {
    auto* cmp = getDescByMnemonic("v_cmp_lt_f64");
    ASSERT_NE(cmp, nullptr);
    EXPECT_TRUE(cmp->has(IF_DPMACC));

    auto* cmpx = getDescByMnemonic("v_cmpx_eq_f64");
    ASSERT_NE(cmpx, nullptr);
    EXPECT_TRUE(cmpx->has(IF_DPMACC));

    // class compares are DPMACC too: they run on the double-precision pipe like
    // the relational f64 compares.
    auto* cmpClass = getDescByMnemonic("v_cmp_class_f64");
    ASSERT_NE(cmpClass, nullptr);
    EXPECT_TRUE(cmpClass->has(IF_DPMACC));

    auto* cmpxClass = getDescByMnemonic("v_cmpx_class_f64");
    ASSERT_NE(cmpxClass, nullptr);
    EXPECT_TRUE(cmpxClass->has(IF_DPMACC));
}

TEST_F(HwInstDescTest, DPMACC_F32NotMarked) {
    // 32-bit arithmetic must not carry DPMACC.
    for (const char* mn : {"v_add_f32", "v_mul_f32", "v_cmp_lt_f32"}) {
        auto* desc = getDescByMnemonic(mn);
        ASSERT_NE(desc, nullptr) << mn;
        EXPECT_FALSE(desc->has(IF_DPMACC)) << mn;
    }
}

// ---------------------------------------------------------------------------
// Grandchild format flag inheritance: v_mul_lo_u32 (VOP3_2SRC_COMMUTATIVE -> VOP3_2SRC -> VOP3)
// Verifies VALU flag propagates through multi-level parent chain.
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, VOP3_2SRC_Commutative_InheritsVALU) {
    auto* desc = getDescByMnemonic("v_mul_lo_u32");
    ASSERT_NE(desc, nullptr);
    EXPECT_TRUE(desc->has(IF_VALU));
    EXPECT_TRUE(desc->has(IF_Commutative));
}

// ---------------------------------------------------------------------------
// VOP3_2SRC shifts: v_lshrrev_b64 / v_lshlrev_b16 (AIHPBLAS-4142)
//
// These are 2-source VALU shifts (dst, shiftAmount, value). They were once
// declared under the 4-field VOP3 format (dst+src0+src1+src2); because a
// partial .operand_fields override inherits all base-format fields, the VOP3
// base left a PHANTOM third source (src2) in each descriptor. The
// StinkyIRVerifier read that phantom field and reported a missing operand
// src[2] (e.g. under PrefetchGL2 codegen on gfx1250). They now live under the
// 3-field VOP3_2SRC format, so the descriptor exposes exactly dst/src0/src1
// with no phantom src2. These tests would FAIL on the pre-fix descriptor
// (fields.size() == 4 with a trailing src2) and PASS post-fix.
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, VOP3_2SRC_VLshrrevB64_NoPhantomSrc2) {
    auto* desc = getDescByMnemonic("v_lshrrev_b64");
    ASSERT_NE(desc, nullptr);
    // VOP3_2SRC inherits MC_VOP3 microcode from its parent format.
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VOP3);

    auto fields = desc->operandFields;
    // Exactly 3 fields: dst + 2 sources. No phantom src2.
    ASSERT_EQ(fields.size(), 3u);

    // D0: 64-bit VGPR destination (size overridden from format default 32).
    EXPECT_TRUE(fields[0].isDest);
    EXPECT_EQ(fields[0].encodeField, EncodeField::vdst);
    EXPECT_EQ(fields[0].fieldType, FieldType::vgpr);
    EXPECT_EQ(fields[0].fieldSizeBits, 64u);

    // S0: 32-bit shift amount (format default, not overridden).
    EXPECT_FALSE(fields[1].isDest);
    EXPECT_EQ(fields[1].encodeField, EncodeField::src0);
    EXPECT_EQ(fields[1].fieldType, FieldType::src);
    EXPECT_EQ(fields[1].fieldSizeBits, 32u);

    // S1: 64-bit value operand (size overridden from format default 32).
    EXPECT_FALSE(fields[2].isDest);
    EXPECT_EQ(fields[2].encodeField, EncodeField::src1);
    EXPECT_EQ(fields[2].fieldType, FieldType::src);
    EXPECT_EQ(fields[2].fieldSizeBits, 64u);

    // No field may be a third source (src2): that was the phantom operand.
    for (const auto& f : fields) {
        EXPECT_NE(f.encodeField, EncodeField::src2) << "v_lshrrev_b64 must not carry a src2 field";
    }
}

TEST_F(HwInstDescTest, VOP3_2SRC_VLshlrevB16_NoPhantomSrc2) {
    auto* desc = getDescByMnemonic("v_lshlrev_b16");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VOP3);

    auto fields = desc->operandFields;
    // Exactly 3 fields: dst + 2 sources. No phantom src2.
    ASSERT_EQ(fields.size(), 3u);

    // D0: 16-bit VGPR destination.
    EXPECT_TRUE(fields[0].isDest);
    EXPECT_EQ(fields[0].encodeField, EncodeField::vdst);
    EXPECT_EQ(fields[0].fieldType, FieldType::vgpr);
    EXPECT_EQ(fields[0].fieldSizeBits, 16u);

    // S0 / S1: both 16-bit source operands.
    EXPECT_FALSE(fields[1].isDest);
    EXPECT_EQ(fields[1].encodeField, EncodeField::src0);
    EXPECT_EQ(fields[1].fieldType, FieldType::src);
    EXPECT_EQ(fields[1].fieldSizeBits, 16u);

    EXPECT_FALSE(fields[2].isDest);
    EXPECT_EQ(fields[2].encodeField, EncodeField::src1);
    EXPECT_EQ(fields[2].fieldType, FieldType::src);
    EXPECT_EQ(fields[2].fieldSizeBits, 16u);

    for (const auto& f : fields) {
        EXPECT_NE(f.encodeField, EncodeField::src2) << "v_lshlrev_b16 must not carry a src2 field";
    }
}

// Regression guard: a genuine 3-source VOP3 op must KEEP its src2. This ensures
// the phantom-src2 fix did not strip src2 from real 3-operand instructions.
// v_lshl_add_u32 = (src0 << src1) + src2, declared under the 4-field VOP3 format.
TEST_F(HwInstDescTest, VOP3_VLshlAddU32_HasSrc2) {
    auto* desc = getDescByMnemonic("v_lshl_add_u32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VOP3);

    auto fields = desc->operandFields;
    // dst + src0 + src1 + src2 = 4 fields.
    ASSERT_EQ(fields.size(), 4u);

    EXPECT_TRUE(fields[0].isDest);
    EXPECT_EQ(fields[0].encodeField, EncodeField::vdst);

    EXPECT_FALSE(fields[3].isDest);
    EXPECT_EQ(fields[3].encodeField, EncodeField::src2);
}

// ---------------------------------------------------------------------------
// VOPC: v_cmp_eq_f32 — compare, promotable to VOP3
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, VOPC_VCmpEqF32) {
    auto* desc = getDescByMnemonic("v_cmp_eq_f32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VOPC);
    EXPECT_EQ(desc->unit, ExecUnit::VALU);
    EXPECT_TRUE(desc->has(IF_VALU));
    EXPECT_EQ(desc->promotedFormat, MicrocodeFormat::MC_VOP3);

    auto fields = desc->operandFields;
    ASSERT_EQ(fields.size(), 3u);

    // D0: vcc (64-bit)
    EXPECT_TRUE(fields[0].isDest);
    EXPECT_EQ(fields[0].encodeField, EncodeField::vdst);
    EXPECT_EQ(fields[0].fieldType, FieldType::vcc);
    EXPECT_EQ(fields[0].fieldSizeBits, 64u);

    // In promoted encoding, D0 becomes sreg
    auto pf = desc->promotedFields;
    ASSERT_EQ(pf.size(), 3u);
    EXPECT_EQ(pf[0].fieldType, FieldType::sreg);
}

// ---------------------------------------------------------------------------
// gfx1250 scalar instructions added with SCC and read-write destination metadata
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, Sop2CarryOutInstructionsWriteSccOnly) {
    for (const char* mnemonic : {"s_add_co_i32", "s_add_co_u32", "s_sub_co_i32"}) {
        auto* desc = getDescByMnemonic(mnemonic);
        ASSERT_NE(desc, nullptr) << mnemonic;
        EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_SOP2) << mnemonic;
        EXPECT_TRUE(desc->has(IF_ImplicitWriteSCC)) << mnemonic;
        EXPECT_FALSE(desc->has(IF_ImplicitReadSCC)) << mnemonic;
    }
}

TEST_F(HwInstDescTest, SAddCoCiU32ReadsAndWritesScc) {
    auto* desc = getDescByMnemonic("s_add_co_ci_u32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_SOP2);
    EXPECT_TRUE(desc->has(IF_ImplicitReadSCC));
    EXPECT_TRUE(desc->has(IF_ImplicitWriteSCC));
}

TEST_F(HwInstDescTest, SAddkCoI32ReadsItsDestinationAndWritesScc) {
    auto* desc = getDescByMnemonic("s_addk_co_i32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_SOPK);
    EXPECT_TRUE(desc->has(IF_ImplicitWriteSCC));
    EXPECT_FALSE(desc->has(IF_ImplicitReadSCC));

    auto fields = desc->operandFields;
    ASSERT_EQ(fields.size(), 2u);
    EXPECT_TRUE(fields[0].isDest);
    EXPECT_TRUE(fields[0].isReadWrite);
    EXPECT_EQ(fields[1].fieldType, FieldType::simm16);
}

TEST_F(HwInstDescTest, SBitsetReadsItsDestinationAndLeavesSccAlone) {
    for (const char* mnemonic : {"s_bitset0_b32", "s_bitset1_b32"}) {
        auto* desc = getDescByMnemonic(mnemonic);
        ASSERT_NE(desc, nullptr) << mnemonic;
        EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_SOP1) << mnemonic;
        EXPECT_FALSE(desc->has(IF_ImplicitWriteSCC)) << mnemonic;
        EXPECT_FALSE(desc->has(IF_ImplicitReadSCC)) << mnemonic;

        auto fields = desc->operandFields;
        ASSERT_EQ(fields.size(), 2u) << mnemonic;
        EXPECT_TRUE(fields[0].isDest) << mnemonic;
        EXPECT_TRUE(fields[0].isReadWrite) << mnemonic;
        EXPECT_EQ(fields[1].fieldType, FieldType::ssrc) << mnemonic;
    }
}

TEST_F(HwInstDescTest, SVersionIsSopkWithImmediateAndIsPreserved) {
    auto* desc = getDescByMnemonic("s_version");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_SOPK);
    EXPECT_TRUE(desc->has(IF_HasSideEffect));

    auto fields = desc->operandFields;
    ASSERT_EQ(fields.size(), 1u);
    EXPECT_EQ(fields[0].fieldType, FieldType::simm16);
}

TEST_F(HwInstDescTest, SWaitIdleAndSCodeEndAreSoppAndPreserved) {
    for (const char* mnemonic : {"s_wait_idle", "s_code_end"}) {
        auto* desc = getDescByMnemonic(mnemonic);
        ASSERT_NE(desc, nullptr) << mnemonic;
        EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_SOPP) << mnemonic;
        EXPECT_TRUE(desc->has(IF_HasSideEffect)) << mnemonic;
        EXPECT_TRUE(desc->operandFields.empty()) << mnemonic;
    }
}

// ---------------------------------------------------------------------------
// v_permlanex16_b32: VGPR data source, two scalar lane selects
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, VPermlanex16B32TakesAVgprAndTwoScalarSelects) {
    auto* desc = getDescByMnemonic("v_permlanex16_b32");
    ASSERT_NE(desc, nullptr);
    EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VOP3);

    auto fields = desc->operandFields;
    ASSERT_EQ(fields.size(), 4u);
    EXPECT_TRUE(fields[0].isDest);
    EXPECT_EQ(fields[0].fieldType, FieldType::vgpr);
    EXPECT_EQ(fields[1].fieldType, FieldType::vgpr);
    EXPECT_EQ(fields[2].fieldType, FieldType::ssrc);
    EXPECT_EQ(fields[3].fieldType, FieldType::ssrc);
}

// ---------------------------------------------------------------------------
// tensor_store_from_lds: same tensor operands as tensor_load_to_lds, but a store
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, TensorStoreFromLdsIsAnOrderedStoreNotALoad) {
    auto* store = getDescByMnemonic("tensor_store_from_lds");
    auto* load = getDescByMnemonic("tensor_load_to_lds");
    ASSERT_NE(store, nullptr);
    ASSERT_NE(load, nullptr);
    EXPECT_EQ(store->microcode, load->microcode);
    EXPECT_EQ(store->unit, load->unit);
    EXPECT_TRUE(store->has(IF_HasSideEffect));
    EXPECT_FALSE(store->has(IF_TENSORLoadToLds));
    EXPECT_TRUE(load->has(IF_TENSORLoadToLds));

    auto storeFields = store->operandFields;
    auto loadFields = load->operandFields;
    ASSERT_EQ(storeFields.size(), loadFields.size());
    for (size_t i = 0; i < storeFields.size(); ++i) {
        EXPECT_EQ(storeFields[i].encodeField, loadFields[i].encodeField) << i;
        EXPECT_EQ(storeFields[i].fieldType, loadFields[i].fieldType) << i;
        EXPECT_EQ(storeFields[i].fieldSizeBits, loadFields[i].fieldSizeBits) << i;
    }
}

// ---------------------------------------------------------------------------
// TENSOR_STORE: tensor_store_from_lds is a tensor store, not a tensor load
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, TensorStoreFromLds_IsATensorStoreOnBothSteppings) {
    for (const GfxArchID a : {arch, getGfxArchID("gfx1250v0")}) {
        uint16_t isaOp = getMnemonicToIsaOpcode("tensor_store_from_lds", a);
        ASSERT_NE(isaOp, GFX::INVALID);
        const HwInstDesc* desc = getMCIDByIsaOp(isaOp, a);
        ASSERT_NE(desc, nullptr);
        EXPECT_TRUE(desc->has(IF_TENSORStoreFromLds));
        EXPECT_TRUE(desc->has(IF_HasSideEffect));
        EXPECT_FALSE(desc->has(IF_TENSORLoadToLds));
        EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VIMAGE);
    }
}

// ---------------------------------------------------------------------------
// DS d16 loads put the value in one half of the destination. ECC makes every
// gfx1250 VGPR write 32 bits wide (hasD16Writes32BitVgpr), so the other half is
// not kept: the destination is a plain 32-bit write, as for the MUBUF and FLAT
// d16 loads, and code that packs two halves merges them with a VALU instruction.
// ---------------------------------------------------------------------------
TEST_F(HwInstDescTest, DS_D16Loads_OnBothSteppings) {
    for (const GfxArchID a : {arch, getGfxArchID("gfx1250v0")}) {
        const auto* info = ArchHelper::getInstance().getArchInfo(a);
        ASSERT_NE(info, nullptr);
        EXPECT_TRUE(info->hasD16Writes32BitVgpr());
        for (const char* name : {"ds_load_u8_d16", "ds_load_u8_d16_hi", "ds_load_i8_d16",
                                 "ds_load_i8_d16_hi", "ds_load_u16_d16", "ds_load_u16_d16_hi"}) {
            uint16_t isaOp = getMnemonicToIsaOpcode(name, a);
            ASSERT_NE(isaOp, GFX::INVALID) << name;
            const HwInstDesc* desc = getMCIDByIsaOp(isaOp, a);
            ASSERT_NE(desc, nullptr) << name;
            EXPECT_EQ(desc->microcode, MicrocodeFormat::MC_VDS) << name;
            EXPECT_EQ(desc->unit, ExecUnit::LDS) << name;
            EXPECT_TRUE(desc->has(IF_DSRead)) << name;
            ASSERT_EQ(desc->operandFields.size(), 2u) << name;
            EXPECT_TRUE(desc->operandFields[0].isDest) << name;
            EXPECT_FALSE(desc->operandFields[0].isReadWrite) << name;
            EXPECT_EQ(desc->operandFields[0].fieldSizeBits, 32u) << name;
        }
    }
}
