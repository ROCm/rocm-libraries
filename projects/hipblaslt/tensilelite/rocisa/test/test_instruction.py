################################################################################
#
# Copyright (C) 2025 Advanced Micro Devices, Inc. All rights reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell cop-
# ies of the Software, and to permit persons to whom the Software is furnished
# to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IM-
# PLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
# FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
# COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
# IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNE-
# CTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
################################################################################

import rocisa
from rocisa.container import sgpr, vgpr
from copy import deepcopy
import math

import pytest

def test_instruction_common():
    from rocisa.instruction import SMovB32

    inst = SMovB32(dst=sgpr(1), src=1.6)
    assert str(inst) == "s_mov_b32 s1, 1.6000000000000001\n"
    assert str(inst.dst) == "s1"
    # Due to conversion between C++ and Python
    assert math.isclose(inst.srcs[0], 1.6, abs_tol=0.000001)
    # You cannot use srcs[0] = 1.3 because it may break the C++ memory layout
    # so nanobind disabled it
    inst.srcs = [1.3]
    assert math.isclose(inst.srcs[0], 1.3, abs_tol=0.000001)
    inst.setSrc(0, 1.4)
    assert math.isclose(inst.srcs[0], 1.4, abs_tol=0.000001)

    inst2 = deepcopy(inst)
    inst.setSrc(0, 2.0)
    assert math.isclose(inst2.srcs[0], 1.4, abs_tol=0.000001)

    from rocisa.instruction import InstructionInputVector
    iiv = InstructionInputVector()
    iiv.append(1.0)
    iiv.append("hello")
    iiv.append(sgpr(1))
    assert str(iiv[2]) == "s1"

    from rocisa.code import Module
    from rocisa.container import vgpr
    from rocisa.instruction import BufferLoadB64
    module = Module("Test")
    module.add(BufferLoadB64(vgpr(1), vgpr(2), vgpr(3), 3))
    assert rocisa.countGlobalRead(module) == 1

def test_instruction_cvt():
    from rocisa.instruction import VCvtF16toF32, VCvtF32toF16, VCvtF32toU32, VCvtU32toF32, \
        VCvtI32toF32, VCvtF32toI32, VCvtFP8toF32, VCvtBF8toF32, VCvtPkFP8toF32, VCvtPkBF8toF32, \
            VCvtPkF32toFP8, VCvtPkF32toBF8, VCvtSRF32toFP8, VCvtSRF32toBF8

    # Test VCvtF16toF32
    inst = VCvtF16toF32(dst=vgpr(1), src=vgpr(2), comment="test comment")
    assert str(inst) == "v_cvt_f32_f16 v1, v2                               // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert inst.comment == "test comment"

    # Test VCvtF32toF16
    inst = VCvtF32toF16(dst=vgpr(1), src=vgpr(2), comment="test comment")
    assert str(inst) == "v_cvt_f16_f32 v1, v2                               // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert inst.comment == "test comment"

    # Test VCvtF32toU32
    inst = VCvtF32toU32(dst=vgpr(1), src=vgpr(2), comment="test comment")
    assert str(inst) == "v_cvt_u32_f32 v1, v2                               // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert inst.comment == "test comment"

    # Test VCvtU32toF32
    inst = VCvtU32toF32(dst=vgpr(1), src=vgpr(2), comment="test comment")
    assert str(inst) == "v_cvt_f32_u32 v1, v2                               // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert inst.comment == "test comment"

    # Test VCvtI32toF32
    inst = VCvtI32toF32(dst=vgpr(1), src=vgpr(2), comment="test comment")
    assert str(inst) == "v_cvt_f32_i32 v1, v2                               // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert inst.comment == "test comment"

    # Test VCvtF32toI32
    inst = VCvtF32toI32(dst=vgpr(1), src=vgpr(2), comment="test comment")
    assert str(inst) == "v_cvt_i32_f32 v1, v2                               // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert inst.comment == "test comment"

    # Test VCvtFP8toF32
    inst = VCvtFP8toF32(dst=vgpr(1), src=vgpr(2), comment="test comment")
    assert str(inst) == "v_cvt_f32_fp8 v1, v2                               // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert inst.comment == "test comment"

    # Test VCvtBF8toF32
    inst = VCvtBF8toF32(dst=vgpr(1), src=vgpr(2), comment="test comment")
    assert str(inst) == "v_cvt_f32_bf8 v1, v2                               // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert inst.comment == "test comment"

    # Test VCvtPkFP8toF32
    inst = VCvtPkFP8toF32(dst=vgpr(1), src=vgpr(2), comment="test comment")
    assert str(inst) == "v_cvt_pk_f32_fp8 v1, v2                            // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert inst.comment == "test comment"

    # Test VCvtPkBF8toF32
    inst = VCvtPkBF8toF32(dst=vgpr(1), src=vgpr(2), comment="test comment")
    assert str(inst) == "v_cvt_pk_f32_bf8 v1, v2                            // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert inst.comment == "test comment"

    # Test VCvtPkF32toFP8
    inst = VCvtPkF32toFP8(dst=vgpr(1), src0=vgpr(2), src1=vgpr(3), comment="test comment")
    assert str(inst) == "v_cvt_pk_fp8_f32 v1, v2, v3                        // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert str(inst.srcs[1]) == "v3"
    assert inst.comment == "test comment"

    # Test VCvtPkF32toBF8
    inst = VCvtPkF32toBF8(dst=vgpr(1), src0=vgpr(2), src1=vgpr(3), comment="test comment")
    assert str(inst) == "v_cvt_pk_bf8_f32 v1, v2, v3                        // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert str(inst.srcs[1]) == "v3"
    assert inst.comment == "test comment"

    # Test VCvtSRF32toFP8
    inst = VCvtSRF32toFP8(dst=vgpr(1), src0=vgpr(2), src1=vgpr(3), comment="test comment")
    assert str(inst) == "v_cvt_sr_fp8_f32 v1, v2, v3                        // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert str(inst.srcs[1]) == "v3"
    assert inst.comment == "test comment"

    # Test VCvtSRF32toBF8
    inst = VCvtSRF32toBF8(dst=vgpr(1), src0=vgpr(2), src1=vgpr(3), comment="test comment")
    assert str(inst) == "v_cvt_sr_bf8_f32 v1, v2, v3                        // test comment\n"
    assert str(inst.dst) == "v1"
    assert str(inst.srcs[0]) == "v2"
    assert str(inst.srcs[1]) == "v3"
    assert inst.comment == "test comment"

def test_instruction_tdm():
    from rocisa.instruction import TensorLoadToLds
    from rocisa.container import sgpr
    inst = TensorLoadToLds(
        group0=sgpr(0, 4),
        group1=sgpr(0, 8),
        group2=sgpr(0, 4),
        group3=sgpr(0, 4),
        comment=""
    )
    assert str(inst) == "tensor_load_to_lds s[0:3], s[0:7], s[0:3], s[0:3]\n"

    try:
        TensorLoadToLds(
            group0=vgpr(0, 4),
            group1=sgpr(0, 8),
            group2=sgpr(0, 4),
            group3=sgpr(0, 4),
            comment=""
        )
        assert False, "Should have raised ValueError"
    except ValueError as e:
        pass

def test_instruction_tdm_2_sgprs():
    from rocisa.instruction import TensorLoadToLds
    from rocisa.container import sgpr
    inst = TensorLoadToLds(
        group0=sgpr(0, 4),
        group1=sgpr(0, 8),
        group2=None,
        group3=None,
        comment=""
    )
    assert str(inst) == "tensor_load_to_lds s[0:3], s[0:7]\n"

    try:
        TensorLoadToLds(
            group0=vgpr(0, 4),
            group1=sgpr(0, 8),
            group2=None,
            group3=None,
            comment=""
        )
        assert False, "Should have raised ValueError"
    except ValueError as e:
        pass

def test_instruction_swait_xcnt():
    from rocisa.instruction import SWaitXCnt

    # Default constructor: xcnt=0, no comment -> "s_wait_xcnt 0\n"
    inst = SWaitXCnt()
    assert str(inst) == "s_wait_xcnt 0\n"
    assert inst.comment == ""

    # Explicit xcnt within range
    inst = SWaitXCnt(xcnt=5)
    assert str(inst) == "s_wait_xcnt 5\n"

    # min(xcnt, 63) clamping: xcnt=100 should clamp to 63
    inst = SWaitXCnt(xcnt=100)
    assert str(inst) == "s_wait_xcnt 63\n"

    # Boundary: xcnt=63 should also produce 63 (not clamped further)
    inst = SWaitXCnt(xcnt=63)
    assert str(inst) == "s_wait_xcnt 63\n"

    # Comment formatting: use relaxed assertions to sidestep alignment math
    inst = SWaitXCnt(xcnt=5, comment="test comment")
    assert inst.comment == "test comment"
    assert str(inst).startswith("s_wait_xcnt 5")
    assert "// test comment" in str(inst)
    assert str(inst).endswith("\n")

    # deepcopy independence: mutate the original AFTER deepcopy and confirm
    # the copy is unaffected (SWaitXCnt does not expose xcnt as a writable
    # attribute, so we mutate the inherited `comment` field).
    inst = SWaitXCnt(xcnt=7, comment="original")
    inst2 = deepcopy(inst)
    inst.comment = "mutated"
    assert inst2.comment == "original"
    assert str(inst2).startswith("s_wait_xcnt 7")
    assert "// original" in str(inst2)
    assert "// mutated" not in str(inst2)

    # Embed in a Module and verify rendered text contains the instruction
    from rocisa.code import Module
    module = Module("Test")
    module.add(SWaitXCnt(xcnt=3))
    assert "s_wait_xcnt 3" in str(module)


def test_instruction_global_wb():
    from rocisa.instruction import GlobalWb
    from rocisa.enum import CacheScope

    # Default constructor: SCOPE_DEV, no comment
    inst = GlobalWb()
    assert str(inst) == "global_wb scope:SCOPE_DEV\n"
    assert inst.scope == CacheScope.SCOPE_DEV
    assert inst.comment == ""

    # SCOPE_NONE: scope modifier omitted
    inst = GlobalWb(scope=CacheScope.SCOPE_NONE)
    assert str(inst) == "global_wb\n"
    assert inst.scope == CacheScope.SCOPE_NONE

    # Alternate scopes: enum -> string conversion
    inst = GlobalWb(scope=CacheScope.SCOPE_CU)
    assert str(inst) == "global_wb scope:SCOPE_CU\n"

    inst = GlobalWb(scope=CacheScope.SCOPE_SE)
    assert str(inst) == "global_wb scope:SCOPE_SE\n"

    inst = GlobalWb(scope=CacheScope.SCOPE_SYS)
    assert str(inst) == "global_wb scope:SCOPE_SYS\n"

    # Comment formatting (relaxed assertions to avoid alignment math)
    inst = GlobalWb(scope=CacheScope.SCOPE_DEV, comment="release fence")
    assert inst.comment == "release fence"
    assert str(inst).startswith("global_wb scope:SCOPE_DEV")
    assert "// release fence" in str(inst)
    assert str(inst).endswith("\n")

    # deepcopy independence: mutate the original `scope` (and comment) after
    # deepcopy and confirm the copy is unaffected.
    inst = GlobalWb(scope=CacheScope.SCOPE_DEV, comment="orig")
    inst2 = deepcopy(inst)
    inst.scope = CacheScope.SCOPE_SYS
    inst.comment = "mutated"
    assert inst2.scope == CacheScope.SCOPE_DEV
    assert inst2.comment == "orig"
    assert str(inst2).startswith("global_wb scope:SCOPE_DEV")
    assert "// orig" in str(inst2)
    assert "// mutated" not in str(inst2)
    assert "SCOPE_SYS" not in str(inst2)

    # Embed in a Module and verify rendered text contains the instruction
    from rocisa.code import Module
    module = Module("Test")
    module.add(GlobalWb(scope=CacheScope.SCOPE_DEV))
    assert "global_wb scope:SCOPE_DEV" in str(module)


def test_instruction_global_inv():
    from rocisa.instruction import GlobalInv
    from rocisa.enum import CacheScope

    # Default constructor: SCOPE_DEV, no comment
    inst = GlobalInv()
    assert str(inst) == "global_inv scope:SCOPE_DEV\n"
    assert inst.scope == CacheScope.SCOPE_DEV
    assert inst.comment == ""

    # SCOPE_NONE: scope modifier omitted
    inst = GlobalInv(scope=CacheScope.SCOPE_NONE)
    assert str(inst) == "global_inv\n"
    assert inst.scope == CacheScope.SCOPE_NONE

    # Alternate scope sanity check
    inst = GlobalInv(scope=CacheScope.SCOPE_CU)
    assert str(inst) == "global_inv scope:SCOPE_CU\n"

    # Comment formatting (relaxed assertions to avoid alignment math)
    inst = GlobalInv(scope=CacheScope.SCOPE_DEV, comment="acquire fence")
    assert inst.comment == "acquire fence"
    assert str(inst).startswith("global_inv scope:SCOPE_DEV")
    assert "// acquire fence" in str(inst)
    assert str(inst).endswith("\n")

    # deepcopy independence: mutate the original `scope` (and comment) after
    # deepcopy and confirm the copy is unaffected.
    inst = GlobalInv(scope=CacheScope.SCOPE_DEV, comment="orig")
    inst2 = deepcopy(inst)
    inst.scope = CacheScope.SCOPE_NONE
    inst.comment = "mutated"
    assert inst2.scope == CacheScope.SCOPE_DEV
    assert inst2.comment == "orig"
    assert str(inst2).startswith("global_inv scope:SCOPE_DEV")
    assert "// orig" in str(inst2)
    assert "// mutated" not in str(inst2)


def test_instruction_scalar_float():
    # gfx12+ scalar-float / scalar-u64 instruction wrappers. Each src is an
    # InstructionInput variant (register | int | double | str); the cases below
    # exercise those arms and assert the emitted mnemonic/operands.
    from rocisa.instruction import SMulF32, SAddF32, SCvtF32U32, SCvtU32F32, \
        VSRcpF32, SMulU64

    # --- SMulF32: s_mul_f32 dst, src0, src1 ---
    inst = SMulF32(sgpr(0), sgpr(1), sgpr(2))
    assert str(inst) == "s_mul_f32 s0, s1, s2\n"
    assert str(inst.dst) == "s0"
    assert str(inst.srcs[0]) == "s1"
    assert str(inst.srcs[1]) == "s2"
    assert str(SMulF32(sgpr(0), sgpr(1), 2)) == "s_mul_f32 s0, s1, 2\n"
    assert str(SMulF32(sgpr(0), "s1", sgpr(2))) == "s_mul_f32 s0, s1, s2\n"

    # --- SAddF32: s_add_f32 dst, src0, src1 ---
    inst = SAddF32(sgpr(0), sgpr(1), sgpr(2))
    assert str(inst) == "s_add_f32 s0, s1, s2\n"
    assert str(inst.dst) == "s0"
    assert str(inst.srcs[0]) == "s1"
    assert str(inst.srcs[1]) == "s2"
    assert str(SAddF32(sgpr(0), sgpr(1), 3)) == "s_add_f32 s0, s1, 3\n"
    # integral doubles get a ".0" suffix
    assert str(SAddF32(sgpr(0), sgpr(1), 2.0)) == "s_add_f32 s0, s1, 2.0\n"

    # --- SCvtF32U32: s_cvt_f32_u32 dst, src ---
    inst = SCvtF32U32(sgpr(0), sgpr(1))
    assert str(inst) == "s_cvt_f32_u32 s0, s1\n"
    assert str(inst.dst) == "s0"
    assert str(inst.srcs[0]) == "s1"
    assert str(SCvtF32U32(sgpr(0), "s2")) == "s_cvt_f32_u32 s0, s2\n"

    # --- SCvtU32F32: s_cvt_u32_f32 dst, src ---
    inst = SCvtU32F32(sgpr(0), sgpr(1))
    assert str(inst) == "s_cvt_u32_f32 s0, s1\n"
    assert str(inst.dst) == "s0"
    assert str(inst.srcs[0]) == "s1"
    assert str(SCvtU32F32(sgpr(0), 1.5)) == "s_cvt_u32_f32 s0, 1.5\n"

    # --- VSRcpF32: v_s_rcp_f32 dst, src (vgpr dst) ---
    inst = VSRcpF32(vgpr(0), sgpr(1))
    assert str(inst) == "v_s_rcp_f32 v0, s1\n"
    assert str(inst.dst) == "v0"
    assert str(inst.srcs[0]) == "s1"
    # vgpr src must stay clean (no s_set_vgpr_msb) under the default ISA
    assert str(VSRcpF32(vgpr(0), vgpr(1))) == "v_s_rcp_f32 v0, v1\n"
    assert str(VSRcpF32(vgpr(0), 0.5)) == "v_s_rcp_f32 v0, 0.5\n"

    # --- SMulU64: s_mul_u64 dst, src0, src1 (64-bit register pairs) ---
    inst = SMulU64(sgpr(0, 2), sgpr(2, 2), sgpr(4, 2))
    assert str(inst) == "s_mul_u64 s[0:1], s[2:3], s[4:5]\n"
    assert str(inst.dst) == "s[0:1]"
    assert str(inst.srcs[0]) == "s[2:3]"
    assert str(inst.srcs[1]) == "s[4:5]"
    assert str(SMulU64(sgpr(0, 2), sgpr(2, 2), 4)) == "s_mul_u64 s[0:1], s[2:3], 4\n"

    # --- Comment formatting (relaxed to sidestep the 50-col alignment pad) ---
    inst = SMulF32(sgpr(0), sgpr(1), sgpr(2), comment="scale")
    assert str(inst).startswith("s_mul_f32 s0, s1, s2")
    assert "// scale" in str(inst)
    assert str(inst).endswith("\n")
    assert inst.comment == "scale"

    # --- deepcopy independence + comment accessor, one per class ---
    for a in [
        SMulF32(sgpr(0), sgpr(1), sgpr(2), comment="orig"),
        SAddF32(sgpr(0), sgpr(1), sgpr(2), comment="orig"),
        SCvtF32U32(sgpr(0), sgpr(1), comment="orig"),
        SCvtU32F32(sgpr(0), sgpr(1), comment="orig"),
        VSRcpF32(vgpr(0), sgpr(1), comment="orig"),
        SMulU64(sgpr(0, 2), sgpr(2, 2), sgpr(4, 2), comment="orig"),
    ]:
        assert a.comment == "orig"
        b = deepcopy(a)
        a.comment = "mutated"
        assert b.comment == "orig"
        assert "// orig" in str(b)
        assert "// mutated" not in str(b)


def test_instruction_vmax_f16_true16():
    # Regression for the true16 (real-true16) activation-clamp defect.
    #
    # On a NoSDWA target (isaVersion 11/12) the v_max_f16 activation clamp must
    # be emitted in true16 form, binding a half-word selector (.l) to every
    # register operand via the NoSDWA-gated t16() helper. The abs() source keeps
    # its suffix *inside* the closing paren: abs(v[..].l) is valid,
    # abs(v[..]).l is not.
    #
    # Assertions are substring/regex based to stay agnostic to the ~50-column
    # comment padding, matching test_instruction_swait_xcnt / _global_wb.
    import os
    import re
    import shutil

    import rocisa
    from rocisa.container import vgpr
    from rocisa.enum import HighBitSel
    from rocisa.instruction import VMaxF16, t16

    # Initialize a NoSDWA gfx11 ISA so t16() selects the true16 path. Resolve
    # the assembler via ROCM_PATH first (matching test_mubuf.py::_isa_context) so
    # this works when ROCm's bin dir is not on PATH (common in CI / Windows).
    isa = (11, 0, 0)
    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    search_path = os.pathsep.join([
        os.path.join(rocm_path, "bin"),
        os.path.join(rocm_path, "lib", "llvm", "bin"),
    ])
    assembler = shutil.which("amdclang++", path=search_path) or "amdclang++"
    ri = rocisa.rocIsa.getInstance()
    prev = ri.getKernel()
    prev_isa, prev_wavefront = tuple(prev.isa), prev.wavefrontSize
    ri.init(isa, assembler, False)
    ri.setKernel(isa, 32)
    assert ri.getArchCaps()["NoSDWA"], "expected NoSDWA cap for gfx11"

    try:
        low = HighBitSel.LOW

        # abs() source (the activation-clamp shape from amax_generator.AMaxKernelGenerator.max_per_data).
        inst = VMaxF16(t16(vgpr("Output"), low), t16(vgpr("Output"), low),
                       t16(vgpr("Value+0", isAbs=True), low))
        s = str(inst)
        assert re.search(
            r"v_max_f16\s+v\[vgprOutput\]\.l,\s+v\[vgprOutput\]\.l,\s+abs\(v\[vgprValue\+0\]\.l\)",
            s,
        ), f"activation clamp not in true16 form: {s!r}"
        # The suffix must be inside the abs() paren, never outside it.
        assert "abs(v[vgprValue+0].l)" in s
        assert "abs(v[vgprValue+0]).l" not in s
        # And it must not be the bare fake16 form.
        assert "abs(v[vgprValue+0])," not in s and not s.rstrip().endswith("abs(v[vgprValue+0])")

        # Plain register sources (the merge_sum shape): every operand gets .l.
        inst2 = VMaxF16(t16(vgpr("Output"), low), t16(vgpr("Output"), low),
                        t16(vgpr("OutputB"), low))
        s2 = str(inst2)
        assert re.search(
            r"v_max_f16\s+v\[vgprOutput\]\.l,\s+v\[vgprOutput\]\.l,\s+v\[vgprOutputB\]\.l",
            s2,
        ), f"merge clamp not in true16 form: {s2!r}"
    finally:
        # Restore whatever ISA was active before, not a fixed one: later modules
        # (e.g. test_container.py on gfx90a) depend on the ISA they configured.
        restore_isa, restore_wavefront = (
            (prev_isa, prev_wavefront) if prev_isa != (0, 0, 0) else ((9, 4, 2), 64))
        ri.init(restore_isa, assembler, False)
        ri.setKernel(restore_isa, restore_wavefront)


# ---------------------------------------------------------------------------
# MFMAInstruction.negAcc: accumulator-only negate (dst = a*b - acc2).
# ---------------------------------------------------------------------------
#
# gfx1251 complex low-precision kernels emit pairs of WMMAs that negate only
# the accumulator input, printed as the " neg_lo:[0,0,1]" modifier. Two things
# are pinned here: an instruction with negAcc unset prints no accumulator-negate
# modifier, leaving its other modifiers as they are, and the modifier lands
# after the matrix_a_reuse / matrix_b_reuse hints. The assembler accepts neg_lo
# only after those hints.

_WMMA_ISA = (12, 5, 1)
_WMMA_BASE = "v_wmma_f32_16x16x32_f16 v[0:7], v[8:15], v[16:23], v[0:7]"
_NEG_ACC = " neg_lo:[0,0,1]"


def _wmma_assembler():
    import os
    import shutil

    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    search_path = os.pathsep.join([
        os.path.join(rocm_path, "bin"),
        os.path.join(rocm_path, "lib", "llvm", "bin"),
    ])
    return shutil.which("amdclang++", path=search_path) or "amdclang++"


@pytest.fixture
def wmma_gfx1251():
    """Bind gfx1251 for one test and yield the assembler path.

    The expected strings below are the gfx1251 WMMA spellings, so the test is
    skipped when the assembler found does not know that target (rocisa then
    probes every WMMA cap as 0 and prints a different mnemonic).
    """
    assembler = _wmma_assembler()
    ri = rocisa.rocIsa.getInstance()
    previous = ri.getKernel()
    previous_indices = dict(ri.getVgprIdx())
    previous_msb = ri.getVgprMsb()
    ri.init(_WMMA_ISA, assembler, False)
    ri.setKernel(_WMMA_ISA, 32)
    try:
        if not ri.getAsmCaps()["HasWMMA_V3"]:
            pytest.skip(f"{assembler} does not assemble gfx1251 WMMA")
        yield assembler
    finally:
        # Hand back the kernel, VGPR index map and MSB that were bound when the
        # test started; setKernel alone resets the last two.
        ri.setKernel(tuple(previous.isa), previous.wavefrontSize)
        for name, index in previous_indices.items():
            ri.setVgprIdx(name, index)
        ri.setVgprMsb(previous_msb)


def _wmma_f16(**kwargs):
    from rocisa.enum import InstType
    from rocisa.instruction import MFMAInstruction

    return MFMAInstruction(instType=InstType.INST_F16, accType=InstType.INST_F32,
                           variant=[16, 16, 32, 1], mfma1k=False,
                           acc=vgpr(0, 8), a=vgpr(8, 8), b=vgpr(16, 8), acc2=vgpr(0, 8),
                           **kwargs)


# (constructor kwargs, text printed after the operands when negAcc is unset)
_WMMA_DEFAULT_CASES = [
    ({}, ""),
    ({"reuseA": True}, " matrix_a_reuse"),
    ({"reuseB": True}, " matrix_b_reuse"),
    ({"reuseA": True, "reuseB": True}, " matrix_a_reuse matrix_b_reuse"),
    ({"neg": True}, " neg_lo:[1,1]"),
    # The operand negate keeps its position ahead of the reuse hints. This string
    # is pinned as text only: the assembler rejects neg_lo before a reuse hint.
    ({"neg": True, "reuseA": True, "reuseB": True}, " neg_lo:[1,1] matrix_a_reuse matrix_b_reuse"),
    ({"comment": "c"}, " // c"),
]

# (constructor kwargs, text printed after the operands when negAcc is set)
_WMMA_NEG_ACC_CASES = [
    ({}, _NEG_ACC),
    ({"reuseA": True}, " matrix_a_reuse" + _NEG_ACC),
    ({"reuseB": True}, " matrix_b_reuse" + _NEG_ACC),
    ({"reuseA": True, "reuseB": True}, " matrix_a_reuse matrix_b_reuse" + _NEG_ACC),
    ({"comment": "c"}, _NEG_ACC + " // c"),
]


@pytest.mark.parametrize("kwargs, suffix", _WMMA_DEFAULT_CASES)
def test_mfma_neg_acc_defaults_off_and_keeps_text(wmma_gfx1251, kwargs, suffix):
    inst = _wmma_f16(**kwargs)
    assert inst.negAcc is False
    assert str(inst) == _WMMA_BASE + suffix + "\n"
    assert _NEG_ACC not in str(inst)


@pytest.mark.parametrize("kwargs, suffix", _WMMA_NEG_ACC_CASES)
def test_mfma_neg_acc_modifier_follows_reuse_hints(wmma_gfx1251, kwargs, suffix):
    inst = _wmma_f16(**kwargs)
    before = str(inst)
    inst.negAcc = True
    assert inst.negAcc is True
    text = str(inst)
    assert text == _WMMA_BASE + suffix + "\n"

    code = text.split(" //")[0].rstrip("\n")
    assert code.endswith(_NEG_ACC)
    assert text.count("neg_lo") == 1
    for hint in ("matrix_a_reuse", "matrix_b_reuse"):
        if hint in before:
            assert code.index(hint) < code.index("neg_lo"), text

    # Clearing the flag restores the text printed without it exactly.
    inst.negAcc = False
    assert str(inst) == before


@pytest.mark.parametrize("kwargs", [c[0] for c in _WMMA_NEG_ACC_CASES])
def test_mfma_neg_acc_text_assembles(wmma_gfx1251, kwargs, tmp_path):
    # The assembler rejects neg_lo ahead of a reuse hint, e.g.
    # " neg_lo:[0,0,1] matrix_a_reuse"; only the order rocisa prints for the
    # accumulator negate is valid, so feed the printed text straight to it.
    import subprocess

    inst = _wmma_f16(**kwargs)
    inst.negAcc = True
    src = tmp_path / "wmma.s"
    src.write_text(str(inst))
    proc = subprocess.run(
        [wmma_gfx1251, "-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx1251",
         "-c", str(src), "-o", str(tmp_path / "wmma.o")],
        capture_output=True, text=True)
    assert proc.returncode == 0, f"{str(inst)!r} rejected:\n{proc.stderr}"


def _wmma_iu8(**kwargs):
    from rocisa.enum import InstType
    from rocisa.instruction import MFMAInstruction

    return MFMAInstruction(instType=InstType.INST_U8, accType=InstType.INST_I32,
                           variant=[16, 16, 64, 1], mfma1k=False,
                           acc=vgpr(0, 8), a=vgpr(8, 8), b=vgpr(16, 8), acc2=vgpr(0, 8),
                           **kwargs)


# negAcc is printed only on a WMMA with an f16, bf16 or f32 accumulator and
# never together with neg. On gfx1251 the assembler rejects the operand bits on
# those forms and accepts them on the integer form (see the next test).
@pytest.mark.parametrize("make, kwargs", [
    (_wmma_f16, {"neg": True}),
    (_wmma_f16, {"neg": True, "reuseA": True, "reuseB": True}),
    (_wmma_iu8, {}),
    (_wmma_iu8, {"neg": True}),
])
def test_mfma_neg_acc_rejects_unencodable_request(wmma_gfx1251, make, kwargs):
    inst = make(**kwargs)
    text = str(inst)  # prints while negAcc is unset
    inst.negAcc = True
    with pytest.raises(RuntimeError, match="negAcc"):
        str(inst)
    with pytest.raises(RuntimeError, match="negAcc"):
        inst.getParams()
    inst.negAcc = False
    assert str(inst) == text


def test_mfma_operand_neg_text_assembles_on_integer_form(wmma_gfx1251, tmp_path):
    import subprocess

    inst = _wmma_iu8(neg=True)
    assert str(inst).rstrip("\n").endswith(" neg_lo:[1,1]"), str(inst)
    src = tmp_path / "wmma.s"
    src.write_text(str(inst))
    proc = subprocess.run(
        [wmma_gfx1251, "-x", "assembler", "-target", "amdgcn-amd-amdhsa", "-mcpu=gfx1251",
         "-c", str(src), "-o", str(tmp_path / "wmma.o")],
        capture_output=True, text=True)
    assert proc.returncode == 0, f"{str(inst)!r} rejected:\n{proc.stderr}"


def test_mfma_neg_acc_survives_copy(wmma_gfx1251):
    import copy

    from rocisa.code import Module

    inst = _wmma_f16(reuseA=True, reuseB=True)
    inst.negAcc = True
    expected = str(inst)

    clone = copy.deepcopy(inst)
    assert clone.negAcc is True
    assert str(clone) == expected

    # The copy owns its flag.
    inst.negAcc = False
    assert clone.negAcc is True
    assert str(clone) == expected
    assert copy.deepcopy(inst).negAcc is False

    # Instructions are copied when a Module is, e.g. for a second loop body.
    module = Module("pair")
    module.add(clone)
    module.add(_wmma_f16(reuseA=True, reuseB=True))
    module_copy = copy.deepcopy(module)
    assert str(module_copy) == str(module)
    assert [i.negAcc for i in module_copy.items()] == [True, False]


@pytest.mark.parametrize("kwargs, neg_acc, modifier", [
    ({}, False, ""),
    ({"neg": True}, False, " neg_lo:[1,1]"),
    ({}, True, _NEG_ACC),
    ({"reuseA": True, "reuseB": True}, True, _NEG_ACC),
])
def test_mfma_neg_acc_params_match_text(wmma_gfx1251, kwargs, neg_acc, modifier):
    inst = _wmma_f16(**kwargs)
    inst.negAcc = neg_acc
    params = inst.getParams()
    assert [str(p) for p in params[:4]] == ["v[0:7]", "v[8:15]", "v[16:23]", "v[0:7]"]
    assert params[4] == modifier

    # str() prints the same operands and the same modifier, once each.
    text = str(inst)
    assert text.startswith(_WMMA_BASE)
    tail = text[len(_WMMA_BASE):]
    assert tail.count("neg_lo") == (1 if modifier else 0)
    assert modifier in tail


def _lower_wmma_lines(instructions, via_logical):
    """Lower the instructions through StinkyTofu and return the emitted WMMA
    lines without their comments."""
    from rocisa.code import Module, SignatureBase

    if not rocisa.isSupportedByStinkyTofu(_WMMA_ISA):
        pytest.skip("gfx1251 not registered in StinkyTofu BackendRegistry")
    mod = Module("neg_acc")
    for inst in instructions:
        mod.add(inst)
    mod.setParent()
    sig = SignatureBase(kernelName="neg_acc", kernArgsVersion=1, codeObjectVersion="4",
                        groupSegmentSize=0, sgprWorkGroup=(1, 1, 0), vgprWorkItem=0,
                        flatWorkGroupSize=32, numSgprPreload=0)
    st = rocisa.toStinkyTofuModule(mod, _WMMA_ISA, "neg_acc", signature=sig,
                                   options={"OptLevel": 0, "LowerViaLogicalIR": via_logical})
    st.runOptimizationPipeline()
    return [line.split("//")[0].strip() for line in st.emitAssembly().splitlines()
            if line.strip().startswith("v_wmma")]


def _neg_lo_tokens(text):
    import re

    return re.findall(r"neg_lo:\[[\d,]*\]", text)


@pytest.mark.parametrize("via_logical", [True, False], ids=["logical", "direct"])
def test_mfma_neg_acc_survives_stinkytofu_lowering(wmma_gfx1251, via_logical):
    """Kernels are printed by StinkyTofu, not by rocisa: both lowering paths
    must keep the accumulator negate and print it after the reuse hints, which
    StinkyTofu sets itself on an instruction followed by one with the same A/B."""
    negated = _wmma_f16()
    negated.negAcc = True
    last = _wmma_f16()
    last.negAcc = True
    lines = _lower_wmma_lines([negated, _wmma_f16(), last], via_logical)
    assert len(lines) == 3
    assert lines[0] == _WMMA_BASE + " matrix_a_reuse matrix_b_reuse" + _NEG_ACC
    assert lines[1].startswith(_WMMA_BASE) and "neg_lo" not in lines[1]
    assert lines[2] == _WMMA_BASE + _NEG_ACC


@pytest.mark.parametrize("via_logical", [True, False], ids=["logical", "direct"])
def test_mfma_neg_modifier_matches_rocisa_after_stinkytofu_lowering(wmma_gfx1251, via_logical):
    """With the operand negate requested, both lowering paths emit the neg_lo
    modifier rocisa prints."""
    inst = _wmma_f16(neg=True)
    expected = _neg_lo_tokens(str(inst))
    assert expected == ["neg_lo:[1,1]"]
    lines = _lower_wmma_lines([inst], via_logical)
    assert len(lines) == 1
    assert lines[0].startswith(_WMMA_BASE)
    assert _neg_lo_tokens(lines[0]) == expected


@pytest.mark.parametrize("via_logical", [True, False], ids=["logical", "direct"])
@pytest.mark.parametrize("make, kwargs", [(_wmma_f16, {"neg": True}), (_wmma_iu8, {})],
                         ids=["with_neg", "integer_acc"])
def test_mfma_neg_acc_unencodable_request_fails_stinkytofu_lowering(wmma_gfx1251, via_logical,
                                                                    make, kwargs):
    """Both lowering paths refuse what rocisa refuses to print."""
    inst = make(**kwargs)
    inst.negAcc = True
    with pytest.raises(RuntimeError, match="negAcc"):
        _lower_wmma_lines([inst], via_logical)


if __name__ == "__main__":
    test_instruction_common()
    test_instruction_cvt()
    test_instruction_tdm()
    test_instruction_tdm_2_sgprs()
    test_instruction_swait_xcnt()
    test_instruction_global_wb()
    test_instruction_global_inv()
    test_instruction_scalar_float()


def test_instruction_literal_operands():
    from rocisa.instruction import VAndOrB32, VPermB32

    insts = [
        (VAndOrB32(dst=vgpr(1), src0=vgpr(2), src1=sgpr(3), src2="0x64006400"),
         "v_and_or_b32 v1, v2, s3, 0x64006400"),
        (VPermB32(dst=vgpr(1), src0=vgpr(2), src1=vgpr(3), src2="0x07060302"),
         "v_perm_b32 v1, v2, v3, 0x07060302"),
    ]
    for inst, text in insts:
        assert str(inst).startswith(text)
        assert str(deepcopy(inst)) == str(inst)


# Pinned to ISAs with fused v_lshl_or_b32; the lowered v_lshlrev_b32 + v_or_b32
# path is only reachable on gfx803, whose ISA init would add ~1.5s.
@pytest.mark.parametrize("isa, wavefront", [((9, 4, 2), 64), ((11, 5, 1), 32)],
                         ids=["gfx942", "gfx1151"])
def test_instruction_literal_operand_lshl_or(isa, wavefront):
    import os
    import shutil
    from rocisa.instruction import VLShiftLeftOrB32

    rocm_path = os.environ.get("ROCM_PATH", "/opt/rocm")
    search_path = os.pathsep.join([
        os.path.join(rocm_path, "bin"),
        os.path.join(rocm_path, "lib", "llvm", "bin"),
    ])
    assembler = shutil.which("amdclang++", path=search_path) or "amdclang++"
    ri = rocisa.rocIsa.getInstance()
    prev = ri.getKernel()
    ri.init(isa, assembler, False)
    ri.setKernel(isa, wavefront)
    try:
        if not ri.getAsmCaps().get("HasLshlOr", 0):
            pytest.skip(f"assembler does not report HasLshlOr for {rocisa.isaToGfx(isa)}")
        inst = VLShiftLeftOrB32(dst=vgpr(1), shiftHex=16, src0=vgpr(2), src1="0x80008000")
        lines = [l.split("//")[0].strip() for l in str(inst).splitlines() if l.strip()]
        assert lines == ["v_lshl_or_b32 v1, v2, 16, 0x80008000"]
        assert str(deepcopy(inst)) == str(inst)
    finally:
        ri.setKernel(tuple(prev.isa), prev.wavefrontSize)
