# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""insertDelayAlu pass: s_delay_alu insertion on targets with the s_delay_alu cap."""

import pytest

from rocisa import instruction as I
from rocisa.asmpass import rocIsaPass, rocIsaPassOption
from rocisa.code import KernelBody, Label, Module
from rocisa.container import sgpr, vgpr

pytestmark = pytest.mark.usefixtures("use_isa")


def _run(body):
    kb = KernelBody("k")
    kb.setGprs(totalVgprs=64, totalAgprs=0, totalSgprs=32)
    kb.addBody(body)
    opt = rocIsaPassOption()
    opt.insertDelayAlu = True
    opt.getCycles = False
    opt.removeDupAssign = False
    rocIsaPass(kb, opt)
    return [line for line in str(body).splitlines() if line.strip()]


def _body(scalar_trans=True):
    body = Module("body")
    sub = Module("sub")
    sub.add(I.VMovB32(dst=vgpr(1), src=0))
    # VALU consumer right after its VALU producer.
    sub.add(I.VAddU32(dst=vgpr(2), src0=vgpr(1), src1=1))
    sub.add(I.SMovB32(dst=sgpr(3), src=1))
    # SALU consumer right after its SALU producer.
    sub.add(I.SAddU32(dst=sgpr(4), src0=sgpr(3), src1=1))
    sub.add(I.VExpF32(dst=vgpr(5), src=vgpr(2)))
    sub.add(I.VMovB32(dst=vgpr(9), src=0))
    sub.add(I.VMovB32(dst=vgpr(10), src=0))
    # Producer is the 3rd previous VALU.
    sub.add(I.VMulF32(dst=vgpr(6), src0=vgpr(5), src1=vgpr(5)))
    for r in range(11, 16):
        sub.add(I.VMovB32(dst=vgpr(r), src=0))
    # Producer (v1) is too far back to need a delay.
    sub.add(I.VAddU32(dst=vgpr(7), src0=vgpr(1), src1=1))
    # Both sources were produced; the most recent producer wins.
    sub.add(I._VLShiftLeftAddU32(dst=vgpr(8), shiftHex=1, src0=vgpr(7), src1=vgpr(2)))
    # SALU consumer two SALUs after its producer: outside the SALU window.
    sub.add(I.SMovB32(dst=sgpr(6), src=2))
    sub.add(I.SMovB32(dst=sgpr(7), src=2))
    sub.add(I.SAddU32(dst=sgpr(8), src0=sgpr(6), src1=1))
    # A TRANS instruction with no dependent consumer (v_s_* exists on gfx12 only).
    if scalar_trans:
        sub.add(I.VSRcpF32(dst=sgpr(9), src=sgpr(2)))
    sub.add(I.DSStoreB32(dstAddr=vgpr(8), src=vgpr(7)))
    sub.add(Label("x", ""))
    body.add(sub)
    single = Module("single")
    single.add(I.SNop(waitState=0))
    body.add(single)
    return body


def test_insert_delay_alu_noop_without_cap(use_isa):
    use_isa((9, 4, 2))
    body = Module("body")
    body.add(I.VMovB32(dst=vgpr(1), src=0))
    body.add(I.VAddU32(dst=vgpr(2), src0=vgpr(1), src1=1))
    lines = _run(body)
    assert not any("s_delay_alu" in line for line in lines)
    assert len(lines) == 2


def _trans_chain_body():
    body = Module("body")
    # A TRANS consumer right after its TRANS producer.
    body.add(I.VSRcpF32(dst=sgpr(5), src=sgpr(2)))
    body.add(I.VSRcpF32(dst=sgpr(6), src=sgpr(5)))
    return body


def test_trans_dependency_is_spelled_trans32(use_isa):
    # The assembler names a transcendental dependency TRANS32_DEP_n, not TRANS_DEP_n.
    use_isa((12, 0, 0), 32)
    lines = _run(_trans_chain_body())
    assert [line.split("//")[0].rstrip() for line in lines] == [
        "v_s_rcp_f32 s5, s2",
        "s_delay_alu instid0(TRANS32_DEP_1)",
        "v_s_rcp_f32 s6, s5",
    ]


def _cross_type_body():
    body = Module("body")
    # SALU consumer of a TRANS result.
    body.add(I.VSRcpF32(dst=sgpr(5), src=sgpr(2)))
    body.add(I.SAddU32(dst=sgpr(6), src0=sgpr(5), src1=1))
    # VALU consumer whose second source (v1) has no producer: the produced source (s7) decides.
    body.add(I.VSRcpF32(dst=sgpr(7), src=sgpr(2)))
    body.add(I.VAddF32(dst=vgpr(4), src0=sgpr(7), src1=vgpr(1)))
    # VALU consumer of a SALU result; the SALU producer is the most recent one.
    body.add(I.VMovB32(dst=vgpr(9), src=0))
    body.add(I.SMovB32(dst=sgpr(8), src=1))
    body.add(I.VAddU32(dst=vgpr(2), src0=sgpr(8), src1=vgpr(9)))
    return body


EXPECTED_CROSS_TYPE_GFX12 = [
    "v_s_rcp_f32 s5, s2",
    "s_delay_alu instid0(TRANS32_DEP_1)",
    "s_add_u32 s6, s5, 1",
    "v_s_rcp_f32 s7, s2",
    "s_delay_alu instid0(TRANS32_DEP_1)",
    "v_add_f32 v4, s7, v1",
    "v_mov_b32 v9, 0",
    "s_mov_b32 s8, 1",
    "s_delay_alu instid0(SALU_CYCLE_1)",
    "v_add_nc_u32 v2, s8, v9",
]


def test_insert_delay_alu_cross_type_dependencies(use_isa):
    # A consumer of another type than its producer is one producer-type instruction away
    # (not zero), transcendental dependencies are spelled TRANS32_DEP_n, and a source
    # without a producer never hides one that has a producer.
    use_isa((12, 0, 0), 32)
    lines = _run(_cross_type_body())
    assert [line.split("//")[0].rstrip() for line in lines] == EXPECTED_CROSS_TYPE_GFX12


def _scalar_producer_body(between):
    body = Module("body")
    body.add(I.SMovB32(dst=sgpr(8), src=1))
    for r in range(between):
        body.add(I.VMovB32(dst=vgpr(30 + r), src=0))
    body.add(I.VAddU32(dst=vgpr(2), src0=sgpr(8), src1=vgpr(20)))
    return body


@pytest.mark.parametrize("between", [0, 1, 3, 6])
def test_scalar_result_is_waited_for_only_by_the_next_instruction(between, use_isa):
    # SALU_CYCLE_1 stalls issue for the one cycle a scalar result still needs when it is
    # read by the very next instruction. Any instruction issued in between uses up that
    # cycle, so a later reader gets no hint.
    use_isa((12, 0, 0), 32)
    hints = [line for line in _run(_scalar_producer_body(between)) if "s_delay_alu" in line]
    if between == 0:
        assert [h.split("//")[0].rstrip() for h in hints] == ["s_delay_alu instid0(SALU_CYCLE_1)"]
    else:
        assert hints == []


@pytest.mark.parametrize("isa,arch,body", [((11, 0, 0), "gfx1100", lambda: _body(False)),
                                           ((12, 0, 0), "gfx1200", _body),
                                           ((12, 0, 0), "gfx1200", _trans_chain_body),
                                           ((12, 0, 0), "gfx1200", _cross_type_body)],
                         ids=["gfx1100", "gfx1200", "gfx1200-trans-chain",
                              "gfx1200-cross-type"])
def test_inserted_delays_assemble(isa, arch, body, use_isa, assemble):
    # Every s_delay_alu the pass emits must be accepted by the real assembler.
    use_isa(isa, 32)
    result = assemble("\n".join(_run(body())), arch)
    assert result.returncode == 0, result.stderr
