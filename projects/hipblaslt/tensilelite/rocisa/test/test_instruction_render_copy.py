# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Sweep the concrete instruction classes exposed by rocisa.instruction.

Every class is built from its nanobind ``__init__`` signature with simple
register/immediate operands, rendered, and deep-copied.  The copy must be a
distinct object of the same type that renders to the identical assembly text.
The rendering sweep is repeated for several ISAs so that the arch-dependent
``toString`` branches are exercised too.
"""

import copy
import inspect
import re

import pytest

from rocisa import instruction as I
from rocisa.code import Module
from rocisa.container import Container, sgpr, vgpr
from rocisa.enum import InstType

pytestmark = pytest.mark.usefixtures("use_isa")


# Classes the generic sweep below cannot build with dummy operands, and why. Every other
# Instruction subclass in rocisa.instruction is swept, so a new instruction is covered
# without touching this file (or fails here until it is given a reason).
_BASE = "base class, not a concrete instruction"
NOT_SWEPT = {
    **dict.fromkeys(
        ["Instruction", "CommonInstruction", "CompositeInstruction", "BranchInstruction",
         "ReadWriteInstruction", "AtomicReadWriteInstruction", "GlobalReadInstruction",
         "GlobalWriteInstruction", "LocalReadInstruction", "LocalWriteInstruction",
         "DSLoadInstruction", "DSStoreInstruction", "FLATReadInstruction",
         "FLATStoreInstruction", "GLOBALLoadInstruction", "GLOBALStoreInstruction",
         "GLOBALAtomicSaddrInstruction", "MUBUFReadInstruction", "MUBUFStoreInstruction",
         "SMemLoadInstruction", "SMemStoreInstruction", "SMemAtomicDecInstruction",
         "SMemAtomicIncInstruction", "VCmpInstruction", "VCmpXInstruction",
         "VCvtInstruction"], _BASE),
    "MacroInstruction": "takes a macro name and argument list (see test_macro_inline.py)",
    "SDelayAlu": "takes DelayALUType operands (see the delay-ALU tests)",
    "MXMFMAInstruction": "needs scale registers (tested below)",
    "GlobalLoadTR16B128": "takes transpose-load operands",
    "GlobalLoadTR8B64": "takes transpose-load operands",
    "TensorLoadToLds": "takes sgpr descriptor groups (see test_tdm_modifiers.py)",
    "TensorStoreFromLds": "takes sgpr descriptor groups (see test_tdm_modifiers.py)",
    "GlobalPrefetchB8": "not supported on any ISA swept here",
}


def test_deepcopy_propagates_operand_clone_failure():
    # A bare Container has no implementation of clone(). Its error must
    # reach the caller even when constructing the copy in Python storage.
    inst = I.VMovB32(dst=Container(), src=1)
    with pytest.raises(RuntimeError, match="clone"):
        copy.deepcopy(inst)


def _swept_classes():
    return sorted(name for name, cls in vars(I).items()
                  if inspect.isclass(cls) and issubclass(cls, I.Instruction)
                  and name not in NOT_SWEPT)


SCALAR_ADDR_ARGS = ("saddr", "base", "sdata", "sbase")


def _split_params(params):
    parts, depth, cur = [], 0, ""
    for ch in params:
        if ch in "([":
            depth += 1
        elif ch in ")]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
            continue
        cur += ch
    if cur.strip():
        parts.append(cur)
    return [p.strip() for p in parts]


def _arg_for(name, ann):
    ann = ann.strip()
    if "RegisterContainer" in ann or ann.startswith("rocisa._rocisa.container.Container"):
        if "Container | int" in ann:
            return vgpr(3)
        return sgpr(4, 2) if name in SCALAR_ADDR_ARGS else vgpr(4, 2)
    if "InstType" in ann:
        return InstType.INST_F32
    if "Sequence[int]" in ann:
        return [32, 32, 8, 1]
    if ann.startswith("bool"):
        return False
    if ann.startswith("int"):
        return 1
    if ann.startswith("float"):
        return 1.0
    if ann.startswith("str"):
        return "c"
    return None


def _build(cls):
    """Construct cls from the first overload of its nanobind signature, filling
    only the required parameters."""
    doc = cls.__init__.__doc__.split("\n")[0]
    m = re.match(r"__init__\(self(?:, )?(.*)\) -> None", doc)
    assert m, doc
    kwargs = {}
    for p in _split_params(m.group(1)):
        if p.startswith("*") or p == "/":
            continue
        name, rest = p.split(":", 1)
        if "=" in rest:
            continue
        kwargs[name.strip()] = _arg_for(name.strip(), rest)
    return cls(**kwargs)


def _check_copy(name):
    cls = getattr(I, name)
    inst = _build(cls)
    text = str(inst)
    assert isinstance(text, str)
    dup = copy.deepcopy(inst)
    assert dup is not inst
    assert type(dup) is cls
    assert str(dup) == text, name
    return text


def test_not_swept_list_names_real_classes():
    # A stale entry would silently stop excluding anything.
    assert [name for name in NOT_SWEPT if not hasattr(I, name)] == []


@pytest.mark.parametrize("isa", [(9, 4, 2), (9, 5, 0), (12, 5, 0)])
@pytest.mark.parametrize("vi", [0, 1])
def test_bf16_factory_preserves_concrete_type_and_shared_destination(isa, vi, use_isa):
    target = use_isa(isa, 64 if isa[0] == 9 else 32)
    fallback = I.VAndB32 if vi else I.VLShiftLeftB32
    expected = I.PVCvtBF16toFP32 if target.getAsmCaps().get("HasBF16CVT") else fallback
    dst = vgpr(1)
    module = Module("convert")
    module.add(I.VCvtBF16toFP32(dst, vgpr(2), vgpr(3), vi))
    inst = module.items()[0]
    assert type(inst) is expected
    assert inst.getParams()[0] is dst
    saved = copy.deepcopy(inst)
    dst.regIdx = 4
    assert inst.getParams()[0].regIdx == 4
    assert saved.getParams()[0].regIdx == 1


@pytest.mark.parametrize("isa,wave", [((9, 4, 2), 64), ((9, 0, 10), 64), ((9, 5, 0), 64),
                                      ((10, 3, 0), 32), ((11, 0, 0), 32), ((12, 0, 0), 32)])
def test_every_instruction_renders_and_copies(isa, wave, use_isa):
    # Smoke test with dummy operands: it cannot judge the text, only that each
    # instruction prints without crashing and that a copy prints the same.
    use_isa(isa, wave)
    texts = {name: _check_copy(name) for name in _swept_classes()}
    # The memory-instruction mnemonics are renamed on gfx11+.
    if isa[0] >= 11:
        assert texts["DSLoadB128"].startswith("ds_load_b128")
        assert texts["BufferLoadB32"].startswith("buffer_load_b32")
    else:
        assert texts["DSLoadB128"].startswith("ds_read_b128")
        assert texts["BufferLoadB32"].startswith("buffer_load_dword")


@pytest.mark.parametrize("isa,load,store", [((9, 4, 2), "ds_read", "ds_write"),
                                             ((11, 0, 0), "ds_load", "ds_store")])
def test_wide_ds_instructions_split_and_copy(isa, load, store, use_isa):
    # The 192/256-bit LDS ops are emitted as two instructions; the second one moves the
    # register forward. Named registers with an offset get that offset bumped.
    use_isa(isa, 64 if isa[0] == 9 else 32)
    from rocisa.container import DSModifiers

    ld = I.DSLoadB192(dst=vgpr("ValuA_X0_I0+0", 6), src=vgpr("LocalReadAddrA"),
                      ds=DSModifiers(offset=32))
    assert str(ld) == (
        f"{load}_b128 v[vgprValuA_X0_I0+0:vgprValuA_X0_I0+0+3], v[vgprLocalReadAddrA] offset:32\n"
        f"{load}_b64 v[vgprValuA_X0_I0+4:vgprValuA_X0_I0+4+1], v[vgprLocalReadAddrA] offset:48\n")
    st192 = I.DSStoreB192(dstAddr=vgpr("LocalWriteAddrA"), src=vgpr("G2LA+0", 6))
    assert str(st192) == (
        f"{store}_b128 v[vgprLocalWriteAddrA], v[vgprG2LA+0:vgprG2LA+0+3]\n"
        f"{store}_b64 v[vgprLocalWriteAddrA], v[vgprG2LA+4:vgprG2LA+4+1] offset:16\n")
    st256 = I.DSStoreB256(dstAddr=vgpr("LocalWriteAddrA"), src=vgpr("G2LA+0", 8))
    assert str(st256) == (
        f"{store}_b128 v[vgprLocalWriteAddrA], v[vgprG2LA+0:vgprG2LA+0+3]\n"
        f"{store}_b128 v[vgprLocalWriteAddrA], v[vgprG2LA+4:vgprG2LA+4+3] offset:16\n")
    for inst in (ld, st192, st256):
        text = str(inst)
        dup = copy.deepcopy(inst)
        assert type(dup) is type(inst) and str(dup) == text
        # Rendering must not mutate the shared register name.
        assert str(inst) == text


@pytest.mark.parametrize("isa,load,store", [((9, 4, 2), "ds_read", "ds_write"),
                                             ((11, 0, 0), "ds_load", "ds_store")])
def test_wide_ds_instructions_with_numeric_and_offsetless_registers(isa, load, store, use_isa):
    # Numeric registers advance their index, and a named register without an offset gains
    # one (both used to crash while printing the second instruction).
    use_isa(isa, 64 if isa[0] == 9 else 32)
    assert str(I.DSLoadB192(dst=vgpr(8, 6), src=vgpr(2))) == (
        f"{load}_b128 v[8:11], v2\n"
        f"{load}_b64 v[12:13], v2 offset:16\n")
    assert str(I.DSStoreB192(dstAddr=vgpr(2), src=vgpr(8, 6))) == (
        f"{store}_b128 v2, v[8:11]\n"
        f"{store}_b64 v2, v[12:13] offset:16\n")
    assert str(I.DSStoreB256(dstAddr=vgpr(2), src=vgpr(8, 8))) == (
        f"{store}_b128 v2, v[8:11]\n"
        f"{store}_b128 v2, v[12:15] offset:16\n")
    assert str(I.DSLoadB192(dst=vgpr("ValuA", 6), src=vgpr("Addr"))) == (
        f"{load}_b128 v[vgprValuA:vgprValuA+3], v[vgprAddr]\n"
        f"{load}_b64 v[vgprValuA+4:vgprValuA+4+1], v[vgprAddr] offset:16\n")
    # Printing must not modify the instruction: a second print is identical.
    inst = I.DSStoreB256(dstAddr=vgpr("Addr"), src=vgpr("G2L", 8))
    assert str(inst) == str(inst)


@pytest.mark.parametrize("isa,arch", [((9, 4, 2), "gfx942"), ((11, 0, 0), "gfx1100")])
def test_wide_ds_numeric_output_assembles(isa, arch, use_isa, assemble):
    # The split instructions the real assembler sees must be valid for the target.
    use_isa(isa, 64 if isa[0] == 9 else 32)
    text = (str(I.DSLoadB192(dst=vgpr(8, 6), src=vgpr(2)))
            + str(I.DSStoreB192(dstAddr=vgpr(2), src=vgpr(8, 6)))
            + str(I.DSStoreB256(dstAddr=vgpr(2), src=vgpr(8, 8))))
    result = assemble(text, arch)
    assert result.returncode == 0, result.stderr


# gfx1250 addresses VGPRs 256 and up through s_set_vgpr_msb, which carries one bank per
# operand slot: value = src0 + (src1 << 2) + (src2 << 4) + (dst << 6). A store has no
# destination: the address is source 0 and the data is source 1.
WIDE_STORE_BANK_CASES = [
    # Low address, high data: only the data slot (source 1) selects the high bank.
    ("DSStoreB192", 2, 264, ["s_set_vgpr_msb 4",
                             "ds_store_b128 v2, v[264-256:267-256]",
                             "ds_store_b64 v2, v[268-256:269-256] offset:16"]),
    ("DSStoreB256", 2, 264, ["s_set_vgpr_msb 4",
                             "ds_store_b128 v2, v[264-256:267-256]",
                             "ds_store_b128 v2, v[268-256:271-256] offset:16"]),
    # High address, low data: only the address slot (source 0).
    ("DSStoreB192", 300, 8, ["s_set_vgpr_msb 1",
                             "ds_store_b128 v[300-256], v[8:11]",
                             "ds_store_b64 v[300-256], v[12:13] offset:16"]),
    ("DSStoreB256", 300, 8, ["s_set_vgpr_msb 1",
                             "ds_store_b128 v[300-256], v[8:11]",
                             "ds_store_b128 v[300-256], v[12:15] offset:16"]),
    # Both high.
    ("DSStoreB256", 300, 264, ["s_set_vgpr_msb 5",
                               "ds_store_b128 v[300-256], v[264-256:267-256]",
                               "ds_store_b128 v[300-256], v[268-256:271-256] offset:16"]),
    # Data straddling the bank boundary: the second half needs its own setting.
    ("DSStoreB192", 2, 252, ["ds_store_b128 v2, v[252:255]",
                             "s_set_vgpr_msb 4",
                             "ds_store_b64 v2, v[256-256:257-256] offset:16"]),
    ("DSStoreB256", 2, 252, ["ds_store_b128 v2, v[252:255]",
                             "s_set_vgpr_msb 4",
                             "ds_store_b128 v2, v[256-256:259-256] offset:16"]),
]


def _printed_from_low_bank(ti, inst):
    """Print ``inst`` with every operand slot starting on the low VGPR bank."""
    ti.setVgprMsb(0)
    return [line.split("//")[0].rstrip() for line in str(inst).splitlines()]


@pytest.mark.parametrize("cls,addr,data,expected", WIDE_STORE_BANK_CASES,
                         ids=[f"{c}-addr{a}-data{d}" for c, a, d, _ in WIDE_STORE_BANK_CASES])
def test_wide_ds_store_vgpr_bank_on_gfx1250(cls, addr, data, expected, use_isa, assemble):
    ti = use_isa((12, 5, 0), 32)
    previous_msb = ti.getVgprMsb()
    try:
        width = 6 if cls == "DSStoreB192" else 8
        lines = _printed_from_low_bank(
            ti, getattr(I, cls)(dstAddr=vgpr(addr), src=vgpr(data, width)))
        assert lines == expected

        # The first half is a plain 128-bit store, so it must select the same banks as
        # DSStoreB128 does for the same address and data registers.
        single = _printed_from_low_bank(ti, I.DSStoreB128(dstAddr=vgpr(addr), src=vgpr(data, 4)))
        assert lines[:len(single)] == single
    finally:
        ti.setVgprMsb(previous_msb)

    result = assemble("\n".join(lines) + "\n", "gfx1250")
    assert result.returncode == 0, result.stderr


def _mx_mfma(**scales):
    return I.MXMFMAInstruction(instType=InstType.INST_F8, accType=InstType.INST_F32,
                               variant=[16, 16, 128, 1], acc=vgpr(0, 4), a=vgpr(4, 8),
                               b=vgpr(12, 8), **scales)


@pytest.mark.parametrize("isa,wave,expected", [
    ((9, 5, 0), 64, "v_mfma_scale_f32_16x16x128_f8f6f4 v[0:3], v[4:11], v[12:19], v[0:3], "
                    "v20, v21 cbsz:0 blgp:0"),
    ((12, 5, 0), 32, "v_wmma_scale_f32_16x16x128_f8f6f4 v[0:3], v[4:11], v[12:19], v[0:3], "
                     "v20, v21 matrix_a_fmt:MATRIX_FMT_FP8 matrix_b_fmt:MATRIX_FMT_FP8"),
])
def test_mx_mfma_renders_and_copies(isa, wave, expected, use_isa):
    # MFMA on gfx9 and WMMA on gfx12 both carry the two scale operands.
    use_isa(isa, wave)
    inst = _mx_mfma(mxsa=vgpr(20), mxsb=vgpr(21))
    assert str(inst).split("//")[0].strip() == expected
    dup = copy.deepcopy(inst)
    assert dup is not inst and str(dup) == str(inst)


@pytest.mark.parametrize("isa,wave", [((9, 5, 0), 64), ((11, 0, 0), 32), ((12, 0, 0), 32),
                                      ((12, 5, 0), 32)])
def test_mx_mfma_without_scale_registers_is_rejected(isa, wave, use_isa):
    # The mnemonic alone does not need the scales (the naming helper builds one without),
    # but printing assembly without them is an error rather than invalid text or a crash.
    use_isa(isa, wave)
    inst = _mx_mfma()
    assert inst.preStr().startswith(("v_mfma_scale_", "v_wmma_scale_"))
    with pytest.raises(RuntimeError, match="scale registers"):
        str(inst)
    with pytest.raises(RuntimeError, match="scale registers"):
        str(_mx_mfma(mxsa=vgpr(20)))


def test_dual_fmac_on_vgpr_msb_target(use_isa, assemble):
    # gfx1250 selects the high VGPR bank with s_set_vgpr_msb; one setting covers both
    # halves of a dual-issue pair, so X and Y must agree per operand slot.
    use_isa((12, 5, 0), 32)
    low = I.VDualFMACF32(dstX=vgpr(1), src0X=vgpr(2), src1X=vgpr(3),
                         dstY=vgpr(4), src0Y=vgpr(5), src1Y=vgpr(6))
    high = I.VDualFMACF32(dstX=vgpr(300), src0X=vgpr(302), src1X=vgpr(303),
                          dstY=vgpr(301), src0Y=vgpr(304), src1Y=vgpr(305))
    low_text = str(low)
    high_text = str(high)
    assert "v_dual_fmac_f32 v1, v2, v3 :: v_dual_fmac_f32 v4, v5, v6" in low_text
    assert "s_set_vgpr_msb" in high_text
    assert copy.deepcopy(high) is not high
    mixed = I.VDualFMACF32(dstX=vgpr(1), src0X=vgpr(2), src1X=vgpr(3),
                           dstY=vgpr(4), src0Y=vgpr(300), src1Y=vgpr(6))
    with pytest.raises(RuntimeError, match="same VGPR MSB bank"):
        str(mixed)

    result = assemble(low_text + high_text, "gfx1250")
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("isa,arch", [((12, 0, 0), "gfx1200"), ((12, 0, 1), "gfx1201")])
def test_dual_fmac_text_on_the_targets_that_ship_it(isa, arch, use_isa, assemble):
    # Shipped gfx1200/gfx1201 kernels use dual-issue FMA (UseDualFMAC, emitted by
    # Components/MAC_F32.py with named registers). There is no VGPR bank on these
    # targets, so the pair prints as one line with no s_set_vgpr_msb.
    use_isa(isa, 32)
    named = I.VDualFMACF32(dstX=vgpr("ValuC+0"), src0X=vgpr("ValuA_X0_I0+0"),
                           src1X=vgpr("ValuB_X0_I0+0"), dstY=vgpr("ValuC+3"),
                           src0Y=vgpr("ValuA_X0_I0+1"), src1Y=vgpr("ValuB_X0_I0+1"))
    assert str(named) == (
        "v_dual_fmac_f32 v[vgprValuC+0], v[vgprValuA_X0_I0+0], v[vgprValuB_X0_I0+0]"
        " :: v_dual_fmac_f32 v[vgprValuC+3], v[vgprValuA_X0_I0+1], v[vgprValuB_X0_I0+1]\n")
    assert str(copy.deepcopy(named)) == str(named)

    numeric = I.VDualFMACF32(dstX=vgpr(1), src0X=vgpr(2), src1X=vgpr(3),
                             dstY=vgpr(4), src0Y=vgpr(5), src1Y=vgpr(6))
    assert str(numeric) == "v_dual_fmac_f32 v1, v2, v3 :: v_dual_fmac_f32 v4, v5, v6\n"
    result = assemble(str(numeric), arch)
    assert result.returncode == 0, result.stderr
