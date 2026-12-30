# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Operand format modifiers belong to f8f6f4 opcodes, not legacy typed MFMA."""

import pytest

import rocisa
from rocisa.code import LogicalLeaf, Module, SignatureBase
from rocisa.container import vgpr
from rocisa.enum import InstType
from rocisa.instruction import MFMAInstruction, SEndpgm


FP8_TYPES = [
    (InstType.INST_F8, "fp8_fp8", "cbsz:0 blgp:0"),
    (InstType.INST_BF8, "bf8_bf8", "cbsz:1 blgp:1"),
    (InstType.INST_F8_BF8, "fp8_bf8", "cbsz:0 blgp:1"),
    (InstType.INST_BF8_F8, "bf8_fp8", "cbsz:1 blgp:0"),
]


def emit_mfma(inst_type, variant):
    registers = variant[0] * variant[1] // 64
    inputs = variant[0] * variant[2] // (64 * 4)
    return str(
        MFMAInstruction(
            instType=inst_type,
            accType=InstType.INST_F32,
            variant=variant,
            mfma1k=False,
            acc=vgpr(0, registers),
            a=vgpr(32, inputs),
            b=vgpr(64, inputs),
        )
    )


@pytest.mark.parametrize("target", [(9, 4, 2), (9, 5, 0)], ids=["gfx942", "gfx950"])
@pytest.mark.parametrize("variant", [[16, 16, 32, 1], [32, 32, 16, 1]])
@pytest.mark.parametrize("inst_type,suffix,modifiers", FP8_TYPES)
def test_typed_fp8_mfma_has_default_broadcast(
    use_isa, target, variant, inst_type, suffix, modifiers
):
    use_isa(target)
    text = emit_mfma(inst_type, variant)
    m, n, k, _ = variant
    assert text.startswith(f"v_mfma_f32_{m}x{n}x{k}_{suffix} ")
    assert "cbsz" not in text
    assert "blgp" not in text


@pytest.mark.parametrize("variant", [[16, 16, 128, 1], [32, 32, 64, 1]])
@pytest.mark.parametrize("inst_type,suffix,modifiers", FP8_TYPES)
def test_f8f6f4_mfma_retains_operand_formats(use_isa, variant, inst_type, suffix, modifiers):
    use_isa((9, 5, 0))
    text = emit_mfma(inst_type, variant)
    m, n, k, _ = variant
    assert text.startswith(f"v_mfma_f32_{m}x{n}x{k}_f8f6f4 ")
    assert modifiers in text


# ---------------------------------------------------------------------------
# gfx1250 WMMA f8f6f4 matrix_*_fmt emit gate (rocisa getArgStr).
#
# gfx1250 production emits through StinkyTofu (ToStinkyAsmPass), so the A/B
# harness (run-yaml.sh / run-cmp.sh, both LowerViaLogicalIR=True) never drives
# rocisa getArgStr()'s HasWMMA_f8f6f4 branch -- the one this refactor moved onto
# the shared mfma_encoding verdict. These end-to-end tests pin that branch by
# emitting real MFMAInstruction text on gfx1250 and checking the matrix_*_fmt /
# neg_lo modifiers directly.
#
# Expected emission is re-derived from the frozen pre-refactor rule using the
# arch's real caps (read at runtime), so the test is an independent Python oracle
# rather than a restatement of the C++ it guards.
# ---------------------------------------------------------------------------

_GFX1250 = (12, 5, 0)

# f8f6f4-family instType -> the gate category rocisa getArgStr uses:
#   "fp8bf8" : pure fp8/bf8 pairs   -> (k > 64) && !useNativeFp8
#   "f4"     : pure f4              -> (m < f4_t) && (n < f4_t)
#   "wide"   : f6/bf6 pairs & mixed -> (k > 64)
_GATE_CATEGORY = {
    InstType.INST_F8: "fp8bf8",
    InstType.INST_BF8: "fp8bf8",
    InstType.INST_F8_BF8: "fp8bf8",
    InstType.INST_BF8_F8: "fp8bf8",
    InstType.INST_F4: "f4",
    InstType.INST_F6: "wide",
    InstType.INST_BF6: "wide",
    InstType.INST_F8_F6: "wide",
    InstType.INST_F8_F4: "wide",
    InstType.INST_B6_F8: "wide",
}


def _caps(isa):
    info = rocisa.rocIsa.getInstance().getIsaInfo(isa)
    return dict(info.asmCaps)


def _cap(caps, name):
    return bool(caps.get(name, 0))


def _expect_matrix_fmt(category, m, n, k, caps, force_scaled):
    """Frozen pre-refactor matrix_*_fmt emit gate, re-derived in Python."""
    if not _cap(caps, "HasWMMA_f8f6f4"):
        return False
    v3 = _cap(caps, "HasWMMA_V3")
    native_fp8 = v3 and (k == 128) and (not force_scaled)
    f4_t = 32 if v3 else 0
    if category == "fp8bf8":
        return (k > 64) and (not native_fp8)
    if category == "f4":
        return (m < f4_t) and (n < f4_t)
    return k > 64


@pytest.fixture
def force_scaled():
    """Set the gfx1250-strict forceScaledWMMA toggle; always restore it."""
    isa = rocisa.rocIsa.getInstance()
    previous = isa.getForceScaledWMMA()

    def apply(value):
        isa.setForceScaledWMMA(value)

    yield apply
    isa.setForceScaledWMMA(previous)


@pytest.mark.skipif(
    not rocisa.isSupportedByStinkyTofu(_GFX1250), reason="gfx1250 backend unavailable"
)
@pytest.mark.parametrize("strict", [False, True], ids=["relaxed", "strict"])
@pytest.mark.parametrize(
    "variant", [[16, 16, 64, 1], [16, 16, 128, 1], [32, 32, 128, 1]]
)
@pytest.mark.parametrize("inst_type", list(_GATE_CATEGORY), ids=lambda t: t.name)
def test_gfx1250_wmma_matrix_fmt_gate(use_isa, force_scaled, inst_type, variant, strict):
    use_isa(_GFX1250)
    force_scaled(strict)
    caps = _caps(_GFX1250)
    if not _cap(caps, "HasWMMA_f8f6f4"):
        pytest.skip("arch lacks HasWMMA_f8f6f4")

    m, n, k, _ = variant
    text = emit_mfma(inst_type, variant)
    expected = _expect_matrix_fmt(_GATE_CATEGORY[inst_type], m, n, k, caps, strict)

    assert ("matrix_a_fmt:" in text) == expected, text
    # The gate drives both matrix operands together.
    assert ("matrix_a_fmt:" in text) == ("matrix_b_fmt:" in text), text


@pytest.mark.skipif(
    not rocisa.isSupportedByStinkyTofu(_GFX1250), reason="gfx1250 backend unavailable"
)
@pytest.mark.parametrize("neg", [False, True], ids=["noneg", "neg"])
def test_gfx1250_wmma_neg_lo_width(use_isa, neg):
    """neg_lo width follows HasWMMA_V1 (negSrcs verdict), via rocisa getArgStr."""
    use_isa(_GFX1250)
    caps = _caps(_GFX1250)
    registers = 16 * 16 // 64
    inputs = 16 * 128 // (64 * 4)
    text = str(
        MFMAInstruction(
            instType=InstType.INST_F8,
            accType=InstType.INST_F32,
            variant=[16, 16, 128, 1],
            mfma1k=False,
            acc=vgpr(0, registers),
            a=vgpr(32, inputs),
            b=vgpr(64, inputs),
            neg=neg,
        )
    )
    if not neg:
        assert "neg_lo" not in text, text
    else:
        expected = " neg_lo:[1,1,1]" if _cap(caps, "HasWMMA_V1") else " neg_lo:[1,1]"
        assert expected in text, text


@pytest.mark.skipif(
    not rocisa.isSupportedByStinkyTofu(_GFX1250), reason="gfx1250 backend unavailable"
)
@pytest.mark.parametrize(
    "inst_type,shape,arch_name,opcode,suffix",
    [
        pytest.param(
            InstType.INST_F8_BF8, (128, 16, 16), "",
            "v_wmma_f32_16x16x128_fp8_bf8", "",
            id="native-fp8-bf8",
        ),
        pytest.param(
            InstType.INST_F8_F4, (128, 16, 8), "",
            "v_wmma_f32_16x16x128_f8f6f4",
            " matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_FP4",
            id="mixed-fp8-fp4",
        ),
        pytest.param(
            InstType.INST_F8_BF8, (128, 16, 16), "gfx1250-strict",
            "v_wmma_scale_f32_16x16x128_f8f6f4",
            ", 0, 0 matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_BF8",
            id="force-scaled",
        ),
        pytest.param(
            InstType.INST_U8, (64, 8, 8), "",
            "v_wmma_i32_16x16x64_iu8", " neg_lo:[1,1]",
            id="integer-negate",
        ),
    ],
)
def test_gfx1250_wmma_wave32_assembles(
    use_isa, force_scaled, assemble, inst_type, shape, arch_name, opcode, suffix
):
    use_isa(_GFX1250, wave=32)
    caps = _caps(_GFX1250)
    if not _cap(caps, "SupportedISA"):
        pytest.skip("assembler lacks gfx1250 support")
    force_scaled(arch_name == "gfx1250-strict")
    k, a_width, b_width = shape
    # Wave32 needs eight accumulator VGPRs. The K=128 input tuples are
    # 16 VGPRs for FP8/BF8 and eight for FP4. Integer WMMA permits neg_lo
    # on the input operands, unlike the FP8 form of the text-only test.
    is_integer = inst_type == InstType.INST_U8
    inst = MFMAInstruction(
        instType=inst_type,
        accType=InstType.INST_I32 if is_integer else InstType.INST_F32,
        variant=[16, 16, k, 1],
        mfma1k=False,
        acc=vgpr(0, 8),
        a=vgpr(16, a_width),
        b=vgpr(32, b_width),
        acc2=vgpr(0, 8),
        neg=is_integer,
    )
    native = str(inst).strip()
    operands = f"v[0:7], v[16:{15 + a_width}], v[32:{31 + b_width}], v[0:7]"
    assert native == f"{opcode} {operands}{suffix}"

    signature = SignatureBase(
        kernelName="wmma_wave32", kernArgsVersion=1, codeObjectVersion="4",
        groupSegmentSize=0, sgprWorkGroup=(1, 1, 0), vgprWorkItem=0,
        flatWorkGroupSize=32, numSgprPreload=0,
    )
    options = {
        "OptLevel": 0, "wavefrontSize": 32, "LowerViaLogicalIR": True, "ArchName": arch_name,
        # Forward the same capabilities as KernelWriter.
        **{name: int(_cap(caps, name)) for name in
           ("HasMFMA", "HasWMMA_V1", "HasWMMA_V3", "HasWMMA_f8f6f4")},
    }
    for eager in (False, True):
        body = Module("wmma_wave32")
        node = rocisa.makeLogicalLeaf(inst, _GFX1250, arch_name) if eager else inst
        if eager:
            assert isinstance(node, LogicalLeaf)
        body.add(node)
        body.add(SEndpgm())
        body.setParent()
        asm = rocisa.toStinkyTofuModule(
            body, _GFX1250, "wmma_wave32", signature=signature, options=options
        ).emitAssembly()
        wmma = [line.partition("//")[0].strip() for line in asm.splitlines()
                if line.lstrip().startswith("v_wmma_")]
        assert wmma == [native], ("eager" if eager else "lazy", wmma)

    # All three paths emitted the same line. Validate the encoding in wave32;
    # the gfx1250 assembler also accepts the scaled form selected by strict.
    result = assemble(native, "gfx1250", wave=32)
    assert result.returncode == 0, f"{native!r} did not assemble:\n{result.stderr}"
