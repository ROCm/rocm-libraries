# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

import pytest

from rocisa.asmpass import rocIsaPass, rocIsaPassOption
from rocisa.code import KernelBody, Label, Module, RegSet, TextBlock
from rocisa.container import EXEC, mgpr, sgpr, vgpr
from rocisa.enum import InstType
from rocisa.instruction import (
    BufferLoadB32,
    BufferStoreB32,
    DSLoadB32,
    DSStore2B64,
    DSStoreB32,
    FlatLoadB32,
    FlatStoreB32,
    GlobalLoadB32,
    GlobalStoreB32,
    MFMAInstruction,
    SAddU32,
    SBranch,
    SLoadB32,
    SMovB32,
    SMovB64,
    SNop,
    SSetPCB64,
    SStoreB32,
    SSwapPCB64,
    VAddCOU32,
    VMovB32,
    _SWaitCnt,
    _SWaitCntVscnt,
)

# Only already-lowered instructions here: the pass lowers composites such as
# SWaitCnt for whichever ISA is current in rocIsa's global state (gfx12 turns it
# into s_wait_dscnt, which the pass doesn't treat as a reset), and that state is
# whatever an earlier test in the process left behind.


def _run(*items, totalSgprs=16, totalVgprs=8):
    body = Module("body")
    for item in items:
        body.add(item)
    kernel = KernelBody("kernel")
    kernel.addBody(body)
    kernel.totalSgprs = totalSgprs
    kernel.totalVgprs = totalVgprs
    options = rocIsaPassOption()
    options.insertDelayAlu = False
    options.removeDupFunc = False
    options.removeDupAssign = True
    options.getCycles = False
    result = rocIsaPass(kernel, options)
    return body, result


def _names(module):
    return [type(item).__name__ for item in module.items()]


def test_repeated_move_is_removed():
    first = SMovB32(sgpr(4), 7)
    body, _ = _run(first, SMovB32(sgpr(4), 7))
    items = body.items()
    assert len(items) == 1 and items[0] is first


def test_move_of_a_different_value_is_kept():
    body, _ = _run(SMovB32(sgpr(4), 7), SMovB32(sgpr(4), 8))
    assert _names(body) == ["SMovB32", "SMovB32"]


@pytest.mark.parametrize(
    "barrier",
    [
        lambda: Label("L", ""),
        lambda: _SWaitCnt(lgkmcnt=0),
        lambda: _SWaitCntVscnt(vscnt=0),
        lambda: SBranch("L"),
    ],
    ids=["label", "waitcnt", "waitcnt-vscnt", "branch"],
)
def test_resetting_barrier_keeps_the_repeated_move(barrier):
    body, _ = _run(SMovB32(sgpr(4), 7), barrier(), SMovB32(sgpr(4), 7))
    assert len(body.items()) == 3


def test_non_resetting_barrier_still_removes_the_repeated_move():
    nop = SNop(3)
    body, _ = _run(SMovB32(sgpr(4), 7), nop, SMovB32(sgpr(4), 7))
    assert _names(body) == ["SMovB32", "SNop"]
    assert nop.getParams() == [3]


def test_one_resetting_barrier_among_several_keeps_the_repeated_move():
    wait = _SWaitCnt(lgkmcnt=0, vmcnt=2)
    body, _ = _run(SMovB32(sgpr(4), 7), SNop(0), wait, SNop(0), SMovB32(sgpr(4), 7))
    assert len(body.items()) == 5
    assert wait.getParams() == [0, 2]


def test_several_non_resetting_barriers_still_remove_the_repeated_move():
    body, _ = _run(SMovB32(sgpr(4), 7), SNop(0), SNop(0), SMovB32(sgpr(4), 7))
    assert _names(body) == ["SMovB32", "SNop", "SNop"]


def test_reset_applies_to_every_tracked_sgpr():
    body, _ = _run(
        SMovB32(sgpr(4), 7),
        SMovB32(sgpr(5), 1),
        Label("L", ""),
        SMovB32(sgpr(5), 1),
        SMovB32(sgpr(4), 7),
    )
    assert len(body.items()) == 5


def test_write_to_the_sgpr_keeps_the_repeated_move():
    body, _ = _run(SMovB32(sgpr(4), 7), SAddU32(sgpr(4), sgpr(4), 1), SMovB32(sgpr(4), 7))
    assert len(body.items()) == 3


def test_write_to_another_sgpr_still_removes_the_repeated_move():
    body, _ = _run(SMovB32(sgpr(4), 7), SAddU32(sgpr(5), sgpr(5), 1), SMovB32(sgpr(4), 7))
    assert _names(body) == ["SMovB32", "SAddU32"]


def test_named_operands_are_resolved_in_place_including_second_destination(use_isa):
    dst = vgpr("Out")
    carry = sgpr("Carry+2", 2)
    src = vgpr("In+1")
    add = VAddCOU32(dst, carry, 1, src)
    _, result = _run(
        RegSet("v", "vgprOut", 1, 0),
        RegSet("s", "sgprCarry", 4, 0),
        RegSet("v", "vgprIn", 5, 0),
        add,
    )
    assert (dst.regIdx, carry.regIdx, src.regIdx) == (1, 6, 6)
    assert result.maxVgpr == 7
    assert add.getParams() == [dst, carry, 1, src]


def test_second_destination_range_is_checked(use_isa):
    with pytest.raises(RuntimeError, match="GPR index out of range"):
        _run(VAddCOU32(vgpr(0), sgpr(14, 2), vgpr(1), 0), totalSgprs=15)


def test_write_to_a_range_covering_the_sgpr_keeps_the_repeated_move():
    body, _ = _run(SMovB32(sgpr(4), 7), SMovB64(sgpr(4, 2), 0), SMovB32(sgpr(4), 7))
    assert len(body.items()) == 3


def test_repeated_move_with_a_comment_becomes_a_comment():
    body, _ = _run(SMovB32(sgpr(4), 7), SMovB32(sgpr(4), 7, "again"))
    items = body.items()
    assert _names(body) == ["SMovB32", "TextBlock"]
    assert isinstance(items[1], TextBlock)
    assert str(items[1]).strip() == "// again (dup assign opt.)"


def test_repeated_move_in_a_nested_module_is_removed():
    inner = Module("inner")
    inner.add(SMovB32(sgpr(4), 7))
    _run(SMovB32(sgpr(4), 7), inner)
    assert inner.items() == []


def test_no_opt_module_is_left_alone():
    noOpt = Module("noOpt")
    noOpt.setNoOpt(True)
    noOpt.add(SMovB32(sgpr(4), 7))
    _run(SMovB32(sgpr(4), 7), noOpt)
    assert _names(noOpt) == ["SMovB32"]


def test_no_opt_module_resets_tracking():
    noOpt = Module("noOpt")
    noOpt.setNoOpt(True)
    noOpt.add(SMovB32(sgpr(4), 8))
    body, _ = _run(SMovB32(sgpr(4), 7), noOpt, SMovB32(sgpr(4), 7))
    assert _names(body) == ["SMovB32", "Module", "SMovB32"]


@pytest.mark.parametrize(
    "item",
    [
        lambda: SMovB32(sgpr(16), 0),
        lambda: VMovB32(vgpr(8), 0),
        lambda: SMovB64(sgpr(15, 2), 0),
        lambda: VMovB32(vgpr(7, 2), 0),
        lambda: SMovB32(mgpr(1), 0),
        lambda: SMovB32(sgpr(-2), 0),
        lambda: VMovB32(vgpr(-2), 0),
    ],
    ids=["sgpr", "vgpr", "sgpr-range", "vgpr-range", "mgpr", "negative-sgpr", "negative-vgpr"],
)
def test_out_of_range_register_is_rejected(item):
    with pytest.raises(RuntimeError, match="GPR index out of range"):
        _run(item())


def test_max_vgpr_is_one_past_the_highest_vgpr_used():
    _, result = _run(VMovB32(vgpr(5), 0), VMovB32(vgpr(2, 2), 0))
    assert result.maxVgpr == 6


@pytest.mark.parametrize("totalVgprs", [0, 8])
def test_no_vgpr_reference_keeps_the_pool_estimate(totalVgprs):
    _, result = _run(SMovB32(sgpr(4), 7), totalVgprs=totalVgprs)
    assert result.maxVgpr == totalVgprs


@pytest.fixture(
    params=[
        pytest.param(
            (lambda data: BufferLoadB32(data, vgpr(0), sgpr(4, 4), "null"), 0, 4),
            id="buffer-load",
        ),
        pytest.param(
            (lambda data: BufferStoreB32(data, vgpr(0), sgpr(4, 4), 0), 0, 4),
            id="buffer-store",
        ),
        pytest.param((lambda data: DSLoadB32(vgpr(0), data), 1, 2), id="ds-load"),
        pytest.param((lambda data: DSStoreB32(vgpr(0), data), 1, 3), id="ds-store"),
        pytest.param(
            (lambda data: DSStore2B64(vgpr(0), vgpr(2, 2), data), 2, 3),
            id="ds-store-second-source",
        ),
        pytest.param((lambda data: FlatLoadB32(data, vgpr(0, 2)), 0, 2), id="flat-load"),
        pytest.param((lambda data: FlatStoreB32(vgpr(0, 2), data), 1, 2), id="flat-store"),
        pytest.param(
            (lambda data: GlobalLoadB32(data, vgpr(0), sgpr(4, 2)), 0, 3),
            id="global-load",
        ),
        pytest.param(
            (lambda data: GlobalStoreB32(vgpr(0), data, sgpr(4, 2)), 1, 3),
            id="global-store",
        ),
    ],
)
def vector_memory_instruction(request):
    return request.param


def test_memory_register_range_is_resolved_and_counted(vector_memory_instruction):
    make_inst, slot, param_count = vector_memory_instruction
    data = vgpr("Data+1", 2)
    inst = make_inst(data)
    reg_set = RegSet("v", "vgprData", 3, 0)
    first = SMovB32(sgpr(4), 7)
    body, result = _run(reg_set, first, inst, SMovB32(sgpr(4), 7))

    assert data.regIdx == 4
    params = inst.getParams()
    assert len(params) == param_count
    assert params[slot] is data
    assert result.maxVgpr == 6
    assert body.items() == [reg_set, first, inst]


def test_memory_register_range_is_checked(vector_memory_instruction):
    make_inst, _, _ = vector_memory_instruction
    with pytest.raises(RuntimeError, match="^GPR index out of range$"):
        _run(make_inst(vgpr(7, 2)))


def test_buffer_scalar_offset_register_is_resolved():
    offset = sgpr("Offset+1")
    store = BufferStoreB32(vgpr(0), vgpr(1), sgpr(4, 4), offset)
    _run(RegSet("s", "sgprOffset", 9, 0), store)
    assert offset.regIdx == 10
    assert store.getParams()[3] is offset


def test_negative_ds_register_reports_the_instruction(use_isa, capfd):
    inst = DSLoadB32(vgpr(0), vgpr(-2))
    with pytest.raises(RuntimeError, match=r"^GPR index out of range \(negative regIdx\)$"):
        _run(inst)
    err = capfd.readouterr().err
    assert "ERROR: negative regIdx detected!" in err
    assert "instruction:  " + str(inst).rstrip() in err


@pytest.mark.parametrize("scalar_memory_inst", [SLoadB32, SStoreB32], ids=["load", "store"])
def test_only_register_in_scalar_memory_instruction_still_invalidates_move(scalar_memory_inst):
    # The graph treats the first slot as a destination when there are other slots.
    # Use a special register and a literal so only the first slot is a GPR.
    data = sgpr("Data+1")
    base = EXEC()
    inst = scalar_memory_inst(data, base, "0")
    reg_set = RegSet("s", "sgprData", 3, 0)
    first, repeated = SMovB32(sgpr(4), 7), SMovB32(sgpr(4), 7)
    body, _ = _run(reg_set, first, inst, repeated)

    assert data.regIdx == 4
    assert inst.getParams() == [data, base, "0"]
    assert body.items() == [reg_set, first, inst, repeated]


@pytest.mark.parametrize(
    "base_index, offset_index", [(15, 4), (2, 16)], ids=["base-range", "offset"]
)
def test_scalar_load_checks_source_register_bounds(base_index, offset_index):
    inst = SLoadB32(sgpr(0), sgpr(base_index, 2), sgpr(offset_index))
    with pytest.raises(RuntimeError, match="^GPR index out of range$"):
        _run(inst)


def test_no_opt_buffer_read_resets_tracking_for_its_scalar_source():
    no_opt = Module("noOpt")
    no_opt.setNoOpt(True)
    load = BufferLoadB32(vgpr(0), vgpr(1), sgpr(4, 4), 0)
    no_opt.add(load)
    first, repeated = SMovB32(sgpr(4), 7), SMovB32(sgpr(4), 7)
    body, _ = _run(first, no_opt, repeated)

    assert body.items() == [first, no_opt, repeated]
    assert no_opt.items() == [load]
    assert load.parent is no_opt


@pytest.mark.parametrize("immediate", [False, True], ids=["register-acc2", "immediate-acc2"])
def test_mfma_resolves_named_operands_and_keeps_all_parameter_slots(use_isa, immediate):
    acc, a, b = vgpr("Data", 4), vgpr("Data+4", 2), vgpr("Data+6", 2)
    acc2 = 1 if immediate else vgpr("Data+8", 4)
    inst = MFMAInstruction(
        instType=InstType.INST_F16,
        accType=InstType.INST_F32,
        variant=[16, 16, 16, 1],
        mfma1k=False,
        acc=acc,
        a=a,
        b=b,
        neg=True,
        **({"acc2_imm": acc2} if immediate else {"acc2": acc2}),
    )
    _run(RegSet("v", "vgprData", 1, 0), inst, totalVgprs=16)

    assert (acc.regIdx, a.regIdx, b.regIdx) == (1, 5, 7)
    if not immediate:
        assert acc2.regIdx == 9
    assert inst.getParams() == [acc, a, b, acc2, " neg_lo:[1,1]"]


@pytest.mark.parametrize("branch_type", [SBranch, SSetPCB64, SSwapPCB64])
def test_branches_resolve_register_operands_and_reset_unrelated_sgprs(branch_type):
    target = sgpr("Target", 2)
    ret_addr = sgpr("Return+2", 2)
    if branch_type is SBranch:
        label = "a_label_long_enough_to_require_heap_storage"
        branch, params = branch_type(label), [label]
    elif branch_type is SSetPCB64:
        branch, params = branch_type(target), [target]
    else:
        branch, params = branch_type(ret_addr, target), [ret_addr, target]

    nested = Module("nested")
    nested.add(branch)
    first, repeated = SMovB32(sgpr(0), 7), SMovB32(sgpr(0), 7)
    body, _ = _run(
        RegSet("s", "sgprTarget", 4, 0),
        RegSet("s", "sgprReturn", 8, 0),
        first,
        nested,
        repeated,
    )

    assert branch.getParams() == params
    if branch_type is not SBranch:
        assert target.regIdx == 4
    if branch_type is SSwapPCB64:
        assert ret_addr.regIdx == 10
    assert body.items()[2:] == [first, nested, repeated]
    assert branch.parent is nested
