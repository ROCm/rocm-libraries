# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Cycle-estimation pass (rocIsaPass with getCycles=True).

These kernels drive the per-thread VALU simulator that evaluates the
"Local Read Addresses" module (used for LDS bank-conflict estimation) and the
loop-body cycle counter across all instruction categories it models.  The
expected cycle counts are characterization values of the current model.
"""

import pytest

import rocisa
from rocisa import instruction as I
from rocisa.asmpass import rocIsaPass, rocIsaPassOption
from rocisa.code import KernelBody, Label, Macro, Module, ValueEndif, ValueIf
from rocisa.container import VCC, DSModifiers, MUBUFModifiers, sgpr, vgpr
from rocisa.enum import InstType

pytestmark = pytest.mark.usefixtures("use_isa")


def _lra_insts():
    """Address computation touching every VALU opcode the simulator models."""
    return [
        I.SMovB32(dst=sgpr(10), src=7),
        I.SMovB32(dst=sgpr(11), src="0x10"),
        I.SMovB32(dst=sgpr(12), src=-3),
        I.VAndB32(dst=vgpr(1), src0=hex(31), src1=vgpr("Serial")),
        I.VLShiftRightB32(dst=vgpr(2), shiftHex=hex(5), src=vgpr("Serial")),
        I.VMulHIU32(dst=vgpr(3), src0=vgpr(1), src1=sgpr(10)),
        I.VMulHII32(dst=vgpr(4), src0=vgpr(1), src1=sgpr(12)),
        I.VAddU32(dst=vgpr(5), src0=vgpr(1), src1=vgpr(2)),
        I.VAddI32(dst=vgpr(6), src0=vgpr(5), src1=sgpr(11)),
        I.VSubU32(dst=vgpr(7), src0=vgpr(6), src1=vgpr(2)),
        I.VSubI32(dst=vgpr(8), src0=vgpr(7), src1=1),
        I.VLShiftLeftB64(dst=vgpr(10, 2), shiftHex=1, src=vgpr(8, 2)),
        I.VLShiftRightB64(dst=vgpr(12, 2), shiftHex=1, src=vgpr(10, 2)),
        I.VOrB32(dst=vgpr(14), src0=vgpr(1), src1=vgpr(3)),
        I.VXorB32(dst=vgpr(15), src0=vgpr(14), src1=vgpr(4)),
        I.VMadU32U24(dst=vgpr(16), src0=vgpr(1), src1=16, src2=vgpr(2)),
        I.VMadI32I24(dst=vgpr(17), src0=vgpr(2), src1=4, src2=vgpr(16)),
        I.VMovB32(dst=vgpr(18), src=vgpr(17)),
        I._VLShiftLeftAddU32(dst=vgpr(19), shiftHex=2, src0=vgpr(1), src1=vgpr(18)),
        I._VAddLShiftLeftU32(dst=vgpr(20), shiftHex=4, src0=vgpr(2), src1=vgpr(1)),
        I.VLShiftLeftB32(dst=vgpr("LocalReadAddrA"), shiftHex=hex(4), src=vgpr(19)),
        I.VLShiftLeftB32(dst=vgpr("LocalReadAddrB"), shiftHex=hex(3), src=vgpr(20)),
        I.VAddCOU32(dst=vgpr("LocalReadAddrB+0"), dst1=VCC(), src0="0x8400",
                    src1=vgpr("LocalReadAddrB+0")),
    ]


def _mfma():
    return I.MFMAInstruction(instType=InstType.INST_F16, accType=InstType.INST_F32,
                             variant=[16, 16, 16, 1], mfma1k=False, acc=vgpr("ValuC+0", 4),
                             a=vgpr("ValuA_X0_I0+0", 2), b=vgpr("ValuB_X0_I0+0", 2))


def _loop_insts():
    mub = MUBUFModifiers(offen=True, offset12=0)
    return [
        Label("LoopBeginL", ""),
        _mfma(),
        I.DSLoadB128(dst=vgpr("ValuA_X0_I0+0", 4), src=vgpr("LocalReadAddrA"),
                     ds=DSModifiers(offset=0)),
        _mfma(),
        _mfma(),
        I.DSLoadB64(dst=vgpr("ValuB_X0_I0+0", 2), src=vgpr("LocalReadAddrB"),
                    ds=DSModifiers(offset=0)),
        # Neither A nor B address: no bank-conflict factor applied.
        I.DSLoadB32(dst=vgpr(30), src=vgpr(40), ds=DSModifiers(offset=0)),
        I.DSLoadU16(dst=vgpr(31), src=vgpr(40), ds=DSModifiers(offset=0)),
        I.BufferLoadB128(dst=vgpr(32, 4), vaddr=vgpr(41), saddr=sgpr("SrdA", 4),
                         soffset=sgpr("ScalarGlobalReadOffsetA+0"), mubuf=mub),
        I.BufferLoadB64(dst=vgpr(36, 2), vaddr=vgpr(41), saddr=sgpr("SrdA", 4), soffset=0,
                        mubuf=mub),
        I.BufferLoadB32(dst=vgpr(38), vaddr=vgpr(41), saddr=sgpr("SrdB", 4), soffset=0,
                        mubuf=mub),
        I.GlobalLoadB32(dst=vgpr(39), vaddr=vgpr(42, 2), saddr=sgpr(20, 2)),
        I.DSStoreB128(dstAddr=vgpr(43), src=vgpr(32, 4)),
        I.DSStoreB64(dstAddr=vgpr(43), src=vgpr(36, 2)),
        I.DSStoreB32(dstAddr=vgpr(43), src=vgpr(38)),
        I.DSStoreB16(dstAddr=vgpr(43), src=vgpr(38)),
        I.DSStoreB8(dstAddr=vgpr(43), src=vgpr(38)),
        I.SWaitCnt(dscnt=0, comment=""),
        I.SBarrier(),
        I.SNop(waitState=0),
        # Instructions after a skip-loop / non-first SIMD loop label are ignored.
        Label("LoopSkipBeginL", ""),
        _mfma(),
        _mfma(),
        Label("LoopBeginL_1", ""),
        _mfma(),
        Label("Other", ""),
        I.SMovB32(dst=sgpr(5), src=1),
        I.SCBranchSCC1(labelName="label_LoopBeginL"),
        # Past the loop-closing branch: not counted.
        _mfma(),
    ]


def _kernel(lra_insts, loop_insts, extra=(), nest=False, loop_name="loopBody",
            lra_name="Local Read Addresses"):
    ti = rocisa.rocIsa.getInstance()
    kb = KernelBody("k")
    rc = ti.getRegCaps()
    kb.setGprs(totalVgprs=rc["MaxVgpr"], totalAgprs=256, totalSgprs=rc["MaxSgpr"])
    top = Module()
    lra = Module(lra_name)
    for inst in lra_insts:
        lra.add(inst)
    if nest:
        wrapper = Module("wrapper")
        wrapper.add(lra)
        top.add(wrapper)
    else:
        top.add(lra)
    for e in extra:
        top.add(e)
    loop = Module(loop_name)
    for inst in loop_insts:
        loop.add(inst)
    top.add(loop)
    kb.addBody(top)
    return kb


def _cycles(kb, num_waves=4):
    opt = rocIsaPassOption()
    opt.getCycles = True
    opt.numWaves = num_waves
    return rocIsaPass(kb, opt).cycles


@pytest.mark.parametrize("isa,wave,expected", [((9, 4, 2), 64, 268), ((9, 5, 0), 64, 272),
                                               ((12, 0, 1), 32, 59)])
def test_cycles_full_loop(isa, wave, expected, use_isa):
    use_isa(isa, wave)
    cycles = _cycles(_kernel(_lra_insts(), _loop_insts()))
    assert cycles == expected
    if isa[0] == 9:
        # gfx9 reports in 4-cycle quad units.
        assert cycles % 4 == 0
    # A "Local Read Addresses" module nested deeper is found as well.
    assert _cycles(_kernel(_lra_insts(), _loop_insts(), nest=True)) == expected


def test_cycles_unsupported_isa_returns_zero(use_isa):
    use_isa((11, 0, 0), 32)
    assert _cycles(_kernel(_lra_insts(), _loop_insts())) == 0


def test_cycles_without_loop_body(use_isa):
    use_isa((9, 4, 2))
    assert _cycles(_kernel(_lra_insts(), _loop_insts(), loop_name="notTheLoop")) == -1


def _lr_do(name, inst):
    mod = Module(name)
    if inst is not None:
        mod.add(inst)
    return mod


@pytest.mark.parametrize("a_inst,b_inst,expected", [
    (lambda: I.DSLoadB64(dst=vgpr(1, 2), src=vgpr(2)),
     lambda: I.DSLoadB32(dst=vgpr(1), src=vgpr(2)), 472),
    (lambda: I.DSStoreB96(dstAddr=vgpr(2), src=vgpr(4, 3)),
     lambda: I.DSStoreB8(dstAddr=vgpr(2), src=vgpr(4)), 472),
    (lambda: I.DSLoadB16(dst=vgpr(1), src=vgpr(2)),
     lambda: I.DSLoadU8(dst=vgpr(1), src=vgpr(2)), 268),
    (lambda: I.DSLoadB128(dst=vgpr(1, 4), src=vgpr(2)), lambda: None, 268),
    (lambda: Label("NoInstHere", ""), lambda: None, 268),
])
def test_cycles_local_read_width_from_local_read_do_modules(a_inst, b_inst, expected, use_isa):
    use_isa((9, 4, 2))
    extra = [_lr_do("LocalReadDoA_I0", a_inst()), _lr_do("LocalReadDoB_I0", b_inst())]
    assert _cycles(_kernel(_lra_insts(), _loop_insts(), extra=extra)) == expected


@pytest.mark.parametrize("isa,expected", [((9, 4, 2), 472), ((9, 5, 0), 496)])
@pytest.mark.parametrize("use_macro", [False, True], ids=["instruction", "macro"])
def test_cycles_with_nested_no_load_loop_reads(isa, expected, use_macro, use_isa):
    use_isa(isa)
    no_load_loop = Module("NoLoadLoop")
    inst_a = I.DSLoadB64(dst=vgpr(1, 2), src=vgpr(2))
    if use_macro:
        macro = no_load_loop.add(Macro("READ_A", ["enabled=1"]))
        macro.add(ValueIf(r"\enabled == 1"))
        macro.add(inst_a)
        macro.add(ValueEndif())
        inst_a = I.MacroInstruction(name="READ_A", args=[])
    read_a = no_load_loop.add(_lr_do("LocalReadDoA_I0", inst_a))
    no_load_loop.add(_lr_do("LocalReadDoB_I0", I.DSLoadB32(dst=vgpr(1), src=vgpr(2))))

    assert _cycles(_kernel(_lra_insts(), _loop_insts(), extra=[no_load_loop], nest=True)) == expected
    (read_inst,) = read_a.items()
    assert isinstance(read_inst, I.DSLoadB64)
    assert read_inst.parent is read_a


@pytest.mark.parametrize("isa", [(9, 4, 2), (9, 5, 0)])
def test_cycles_missing_local_read_addresses_raises(isa, use_isa):
    use_isa(isa)
    with pytest.raises(RuntimeError) as exc:
        _cycles(_kernel(_lra_insts(), _loop_insts(), lra_name="somethingElse"))
    assert str(exc.value) == 'Error: "Local Read Addresses" module not found in kernel'


@pytest.mark.parametrize("bad_inst,msg", [
    (lambda: I.VAddF32(dst=vgpr(50), src0=vgpr(1), src1=vgpr(2)), "Unsupported instruction"),
    (lambda: I.VAddU32(dst=vgpr(50), src0="abc", src1=vgpr(2)), "unknown handled string"),
    (lambda: I.VAddU32(dst=vgpr(50), src0=1.5, src1=vgpr(2)), "unhandled argument"),
])
def test_cycles_simulator_rejects_unmodelled_operands(bad_inst, msg, use_isa):
    use_isa((9, 4, 2))
    with pytest.raises(RuntimeError, match=msg):
        _cycles(_kernel(_lra_insts() + [bad_inst()], _loop_insts()))
