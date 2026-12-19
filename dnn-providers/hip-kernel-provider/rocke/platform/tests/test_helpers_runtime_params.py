# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host tests of ``rocke.helpers.runtime_params`` (CPU only).

* API contract: one i32 kernarg word, bit per name, gates computed once in the
  prologue, the launcher signature item and the packed value;
* IR shape of a small kernel: one kernarg dword, one prologue compare per flag,
  ``uniform_if`` as one branch, ``unswitch`` as one branch above two loop copies;
* misuse errors: a non-i1 or non-flag condition, a flag before ``declare``, an
  in-loop gate, mismatched branch results, a duplicate hoisted name.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

_PLATFORM_PY = str(Path(__file__).resolve().parents[1] / "python")
if _PLATFORM_PY not in sys.path:
    sys.path.insert(0, _PLATFORM_PY)

from rocke.core.ir import F32, I32, IRBuilder, PtrType
from rocke.core.lower_llvm import lower_kernel_to_llvm
from rocke.helpers.runtime_params import (
    FLAG_PARAM,
    RuntimeFlags,
    hoist_uniform,
    uniform_if,
    unswitch,
)
from rocke.helpers.spec import SignatureBuilder


def _kernel_with_loop_and_gate(names=("softcap",)):
    """n-trip loop whose body differs by the flag; returns (builder, flags)."""
    b = IRBuilder("rt_params_test")
    n = b.param("n", I32)
    b.param("out", PtrType(F32, "global"), writeonly=True, align=4)
    flags = RuntimeFlags(names)
    flags.declare(b)
    return b, n, flags


def _loop_copy(b, n, feature_on: bool):
    tag = "on" if feature_on else "off"
    zero, one = b.const_i32(0), b.const_i32(1)
    loop = b.scf_for_iter(
        zero, n, one, [(f"acc_{tag}", b.const_f32(0.0))], iv_name=f"kv_tile_{tag}"
    )
    with loop as (_iv, carry):
        (acc,) = carry
        b.scf_yield(b.fadd(acc, b.const_f32(1.0)) if feature_on else acc)
    return loop.results


def _onoff(on: bool) -> str:
    return "on" if on else "off"


def _named_loop_copy(b, n, tag: str):
    zero, one = b.const_i32(0), b.const_i32(1)
    loop = b.scf_for_iter(
        zero, n, one, [(f"acc_{tag}", b.const_f32(0.0))], iv_name=f"kv_tile_{tag}"
    )
    with loop as (_iv, carry):
        b.scf_yield(carry[0])
    return loop.results


def _lowered(b) -> str:
    return lower_kernel_to_llvm(b.kernel, arch="gfx950")


# --- API contract -------------------------------------------------------------


def test_bits_follow_declaration_order_and_pack_sets_named_bits():
    flags = RuntimeFlags(("sinks", "emit_lse", "softcap"))
    assert flags.bits == {"sinks": 1, "emit_lse": 2, "softcap": 4}
    assert flags.pack([]) == 0
    assert flags.pack(["softcap"]) == 4
    assert flags.pack(["sinks", "emit_lse"]) == 3


def test_pack_rejects_unknown_name():
    with pytest.raises(KeyError):
        RuntimeFlags(("sinks",)).pack(["softcap"])


@pytest.mark.parametrize(
    "names, match",
    [
        (("a", "a"), "duplicate"),
        (tuple(f"f{i}" for i in range(32)), "at most 31"),
    ],
)
def test_construction_rejects_duplicates_and_overflow(names, match):
    with pytest.raises(ValueError, match=match):
        RuntimeFlags(names)


def test_signature_appends_one_i32_word_last():
    sb = SignatureBuilder().scalar("num_seqs", "i32")
    RuntimeFlags(("sinks", "softcap")).append_signature(sb)
    items = sb.build()
    assert [it["name"] for it in items] == ["num_seqs", FLAG_PARAM]
    assert items[-1] == {"name": FLAG_PARAM, "type": "i32"}


def test_no_names_emits_no_word_and_no_signature_item():
    b = IRBuilder("empty")
    flags = RuntimeFlags(())
    assert flags.declare(b) is None
    assert not flags
    sb = SignatureBuilder().scalar("num_seqs", "i32")
    flags.append_signature(sb)
    assert [it["name"] for it in sb.build()] == ["num_seqs"]
    assert b.kernel.params == []


def test_declare_twice_is_refused():
    b, _n, flags = _kernel_with_loop_and_gate()
    with pytest.raises(RuntimeError, match="already declared"):
        flags.declare(b)


def test_flag_before_declare_is_refused():
    flags = RuntimeFlags(("softcap",))
    with pytest.raises(RuntimeError, match="before declare"):
        flags.flag("softcap")


def test_flag_unknown_name_is_refused():
    _b, _n, flags = _kernel_with_loop_and_gate()
    with pytest.raises(KeyError):
        flags.flag("sinks")


# --- IR shape -----------------------------------------------------------------


def test_one_kernarg_word_and_one_prologue_compare_per_flag():
    b, _n, flags = _kernel_with_loop_and_gate(("sinks", "softcap"))
    flags.flag("sinks")
    flags.flag("softcap")
    ll = _lowered(b)
    define = next(line for line in ll.splitlines() if line.startswith("define "))
    assert define.count(f"i32 %{FLAG_PARAM}") == 1
    assert define.split(") #", 1)[0].endswith(f", i32 %{FLAG_PARAM}")  # last kernarg
    assert ll.count(f"and i32 %{FLAG_PARAM}, ") == 2
    assert len(re.findall(r"icmp ne i32 %and_\d+, 0", ll)) == 2


def test_uniform_if_is_one_branch_with_phi_result():
    b, _n, flags = _kernel_with_loop_and_gate(("sinks",))
    gate = flags.flag("sinks")
    (out,) = uniform_if(
        b,
        gate,
        lambda: [b.const_f32(1.0)],
        lambda: [b.const_f32(2.0)],
        result_types=[F32],
    )
    assert out.type == F32
    ll = _lowered(b)
    assert ll.count("br i1 ") == 1
    assert "if.then" in ll and "if.else" in ll


def test_unswitch_emits_one_branch_above_two_loop_copies():
    b, n, flags = _kernel_with_loop_and_gate(("softcap",))
    (acc,) = unswitch(
        b,
        flags.flag("softcap"),
        lambda on: _loop_copy(b, n, on),
        result_types=[F32],
    )
    assert acc.type == F32
    ll = _lowered(b)
    assert sorted(set(re.findall(r"%(kv_tile_\w+) = phi i32", ll))) == [
        "kv_tile_off",
        "kv_tile_on",
    ]
    # One gate branch outside the loops plus one exit test per loop copy.
    assert ll.count("br i1 ") == 1 + 2
    gate = ll.index("br i1 %ne")
    assert gate < ll.index("kv_tile_on") < ll.index("kv_tile_off")


def test_unswitch_copies_compose_for_two_flags():
    b, n, flags = _kernel_with_loop_and_gate(("softcap", "sinks"))

    def outer(on_a):
        return unswitch(
            b,
            flags.flag("sinks"),
            lambda on_b: _named_loop_copy(b, n, _onoff(on_a) + "_" + _onoff(on_b)),
            result_types=[F32],
        )

    unswitch(b, flags.flag("softcap"), outer, result_types=[F32])
    ll = _lowered(b)
    assert sorted(set(re.findall(r"%(kv_tile_\w+) = phi i32", ll))) == [
        "kv_tile_off_off",
        "kv_tile_off_on",
        "kv_tile_on_off",
        "kv_tile_on_on",
    ]


def test_hoist_uniform_emits_once_and_recompute_emits_per_use():
    b, _n, _flags = _kernel_with_loop_and_gate(("softcap",))
    cached = hoist_uniform(
        b, "cached", lambda bb: bb.add(bb.const_i32(3), bb.const_i32(4))
    )
    assert cached() is cached()
    again = hoist_uniform(
        b, "re", lambda bb: bb.add(bb.const_i32(3), bb.const_i32(4)), recompute=True
    )
    assert again() is not again()
    assert again().type == I32


def test_hoist_uniform_duplicate_name_is_refused():
    b, _n, _flags = _kernel_with_loop_and_gate(("softcap",))
    hoist_uniform(b, "v", lambda bb: bb.const_i32(1))
    with pytest.raises(ValueError, match="already hoisted"):
        hoist_uniform(b, "v", lambda bb: bb.const_i32(2))


# --- misuse -------------------------------------------------------------------


def test_f32_value_as_condition_is_refused():
    b, _n, _flags = _kernel_with_loop_and_gate(("softcap",))
    with pytest.raises(TypeError, match="float condition"):
        uniform_if(b, b.const_f32(1.0), lambda: None)


def test_fcmp_condition_is_refused_as_not_a_flag_gate():
    b, _n, _flags = _kernel_with_loop_and_gate(("softcap",))
    fcond = b.fcmp("ogt", b.const_f32(1.0), b.const_f32(0.0))
    with pytest.raises(ValueError, match="RuntimeFlags.flag"):
        uniform_if(b, fcond, lambda: None)


def test_gate_not_from_a_flag_is_refused():
    b, _n, _flags = _kernel_with_loop_and_gate(("softcap",))
    per_lane = b.cmp_lt(b.const_i32(1), b.const_i32(2))
    with pytest.raises(ValueError, match="RuntimeFlags.flag"):
        uniform_if(b, per_lane, lambda: None)


def test_gate_inside_loop_is_refused():
    b, n, flags = _kernel_with_loop_and_gate(("softcap",))
    gate = flags.flag("softcap")
    zero, one = b.const_i32(0), b.const_i32(1)
    loop = b.scf_for_iter(
        zero, n, one, [("acc_x", b.const_f32(0.0))], iv_name="kv_tile_x"
    )
    with loop as (_iv, carry):
        with pytest.raises(RuntimeError, match="inside a loop body"):
            uniform_if(b, gate, lambda: None)
        with pytest.raises(RuntimeError, match="inside a loop body"):
            unswitch(b, gate, lambda on: [carry[0]], result_types=[F32])
        b.scf_yield(carry[0])


def test_unswitch_branch_types_must_match_result_types():
    b, _n, flags = _kernel_with_loop_and_gate(("softcap",))
    with pytest.raises(TypeError, match="expected"):
        unswitch(
            b, flags.flag("softcap"), lambda on: [b.const_i32(0)], result_types=[F32]
        )


def test_uniform_if_result_count_must_match():
    b, _n, flags = _kernel_with_loop_and_gate(("sinks",))
    with pytest.raises(ValueError, match="yields 2 values, expected 1"):
        uniform_if(
            b,
            flags.flag("sinks"),
            lambda: [b.const_f32(1.0), b.const_f32(2.0)],
            lambda: [b.const_f32(0.0)],
            result_types=[F32],
        )


def test_uniform_if_with_results_needs_else():
    b, _n, flags = _kernel_with_loop_and_gate(("sinks",))
    with pytest.raises(ValueError, match="needs else_fn"):
        uniform_if(
            b, flags.flag("sinks"), lambda: [b.const_f32(1.0)], result_types=[F32]
        )
