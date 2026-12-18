# Copyright Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

from copy import deepcopy

import pytest

from rocisa.asmpass import rocIsaPass, rocIsaPassOption
from rocisa.code import KernelBody, Label, Module
from rocisa.container import sgpr
from rocisa.instruction import SAddI32, SEndpgm, SSwapPCB64


def _add_activation_function(parent, label, width=1):
    act_func = Module(f"ActFunc_VW{width}_Sgpr0_Tmp0_0")
    label_module = Module(f"{label}_module")
    label_module.add(Label(label, ""))
    act_func.add(label_module)
    parent.add(act_func)
    return act_func


def _remove_duplicate_functions(body):
    kernel = KernelBody("test")
    kernel.addBody(body)
    options = rocIsaPassOption()
    options.insertDelayAlu = False
    options.removeDupFunc = True
    options.removeDupAssign = False
    options.getCycles = False
    rocIsaPass(kernel, options)


def test_swappc_callee_funcs_survive_deepcopy():
    inst = SSwapPCB64(dst=sgpr(26, 2), src=sgpr(12, 2))
    inst.calleeFuncs = ["label_Activation_Relu_VW1", "label_Activation_Gelu_VW1"]

    copied = deepcopy(inst)
    inst.calleeFuncs = ["changed", "label_Activation_Gelu_VW1"]

    assert inst.calleeFuncs == ["changed", "label_Activation_Gelu_VW1"]
    assert copied.calleeFuncs == ["label_Activation_Relu_VW1", "label_Activation_Gelu_VW1"]


def test_module_callable_metadata_survives_deepcopy():
    mod = Module("label_Activation_Relu_VW1")
    mod.isCallable = True
    mod.callableName = "label_Activation_Relu_VW1"

    copied = deepcopy(mod)

    assert copied.isCallable
    assert copied.callableName == "label_Activation_Relu_VW1"


def test_remove_duplicated_function_canonicalizes_swappc_callees():
    body = Module("body")

    for label in ("Activation_Relu_VW1_0", "Activation_Relu_VW1_1"):
        _add_activation_function(body, label)

    swappc = SSwapPCB64(dst=sgpr(26, 2), src=sgpr(12, 2))
    swappc.calleeFuncs = ["label_Activation_Relu_VW1_1"]
    body.add(swappc)

    _remove_duplicate_functions(body)

    assert swappc.calleeFuncs == ["label_Activation_Relu_VW1_0"]


def test_remove_duplicated_function_preserves_non_duplicate_swappc_callees():
    body = Module("body")

    for label in ("Activation_Relu_VW1_0", "Activation_Relu_VW1_1"):
        _add_activation_function(body, label)

    swappc = SSwapPCB64(dst=sgpr(26, 2), src=sgpr(12, 2))
    swappc.calleeFuncs = [
        "label_Activation_Relu_VW1_1",
        "label_Activation_Gelu_VW1_1",
        "label_Activation_Relu_VW1_10",
        "label_Activation_Relu_VW1_0",
    ]
    body.add(swappc)

    _remove_duplicate_functions(body)

    assert swappc.calleeFuncs == [
        "label_Activation_Relu_VW1_0",
        "label_Activation_Gelu_VW1_1",
        "label_Activation_Relu_VW1_10",
        "label_Activation_Relu_VW1_0",
    ]


def test_remove_duplicated_function_preserves_depth_first_group_order():
    body = Module("body")
    outer = Module("outer")
    inner = Module("inner")
    body.add(outer)
    outer.add(inner)

    vw4 = _add_activation_function(inner, "Activation_Relu_VW4_0", width=4)
    vw1 = _add_activation_function(outer, "Activation_Relu_VW1_0")
    _add_activation_function(body, "Activation_Relu_VW1_1")
    _add_activation_function(body, "Activation_Relu_VW4_1", width=4)
    vw2 = _add_activation_function(body, "Activation_Relu_VW2_0", width=2)

    _remove_duplicate_functions(body)

    outer_after, singleton, tail, end = body.items()
    assert outer_after is outer
    assert singleton is vw2
    assert vw2.parent is body
    assert outer.items() == [inner]
    assert inner.items() == []
    assert tail.name == "AddToLast"
    assert tail.items() == [vw4, vw1]
    assert tail.parent is body
    assert vw4.parent is tail
    assert vw1.parent is tail
    assert isinstance(end, SEndpgm)
    assert end.parent is body


def test_remove_duplicated_function_rewrites_nested_branch_offsets():
    body = Module("body")
    _add_activation_function(body, "Activation_Relu_VW1_0")
    _add_activation_function(body, "Activation_Relu_VW1_1")

    outer = Module("outer")
    body.add(outer)
    unmatched_calc = Module("InsertActFuncCallAddrCalc_unmatched")
    outer.add(unmatched_calc)
    unmatched_target = SAddI32(
        sgpr(12), "label_Activation_Gelu_VW1_7", 4, "target branch offset"
    )
    unmatched_calc.add(unmatched_target)

    branch_calc = Module("InsertActFuncCallAddrCalc")
    outer.add(branch_calc)
    equal_count = SAddI32(
        sgpr(12), "label_Activation_Relu_VW1_1", 4, "target branch offset"
    )
    extra_underscore = SAddI32(
        sgpr(12), "label_Activation_Gelu_VW1_0_1", 4, "target branch offset"
    )
    other_add = SAddI32(sgpr(12), "label_Activation_Relu_VW1_1", 4, "other offset")
    branch_calc.add(equal_count)
    branch_calc.add(extra_underscore)
    branch_calc.add(other_add)

    _remove_duplicate_functions(body)

    assert equal_count.srcs == ["label_Activation_Relu_VW1_0", 4]
    assert extra_underscore.srcs == ["label_Activation_Gelu_VW1_0", 4]
    assert other_add.srcs == ["label_Activation_Relu_VW1_1", 4]
    assert unmatched_target.srcs == ["label_Activation_Gelu_VW1_7", 4]
    assert branch_calc.items() == [equal_count, extra_underscore, other_add]
    assert all(inst.parent is branch_calc for inst in branch_calc.items())


@pytest.mark.parametrize("srcs", ([17, 4], []), ids=("non-string", "empty"))
def test_remove_duplicated_function_skips_branch_offsets_without_label(srcs):
    body = Module("body")
    _add_activation_function(body, "Activation_Relu_VW1_0")
    _add_activation_function(body, "Activation_Relu_VW1_1")

    branch_calc = Module("InsertActFuncCallAddrCalc")
    body.add(branch_calc)
    no_label = SAddI32(sgpr(12), 17, 4, "target branch offset")
    no_label.srcs = srcs
    branch_calc.add(no_label)
    target = SAddI32(sgpr(12), "label_Activation_Relu_VW1_1", 4, "target branch offset")
    branch_calc.add(target)

    _remove_duplicate_functions(body)

    assert no_label.srcs == srcs
    assert target.srcs == ["label_Activation_Relu_VW1_0", 4]


def test_remove_duplicated_function_rejects_incorrect_activation_label():
    body = Module("body")
    _add_activation_function(body, "Activation_Relu_VW1_0")
    _add_activation_function(body, "Activation_Relu_VW1_0_1_2")

    outer = Module("outer")
    body.add(outer)
    branch_calc = Module("InsertActFuncCallAddrCalc")
    outer.add(branch_calc)
    branch_calc.add(
        SAddI32(sgpr(12), "label_Activation_Relu_VW1_0_1_2", 4, "target branch offset")
    )

    with pytest.raises(RuntimeError, match="^Incorrect Activation Label$"):
        _remove_duplicate_functions(body)
