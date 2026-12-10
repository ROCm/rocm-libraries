# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``global_flag_wait_ge_bounded`` and the ``scope`` of ``global_atomic_add``.

Builder refusals, verifier errors, HIP and LLVM text. A bounded wait always
polls at least once and returns the last value read, in both lowerers; a
constant ``max_polls < 1`` is refused by the builder. ``ordering`` is one of
monotonic / acquire / seq_cst (the orderings a load can carry), checked by the
builder, the verifier and both lowerers.
"""

from __future__ import annotations

import re

import pytest

from rocke.core.ir import I32, IRBuilder, PtrType
from rocke.core.lower_hip import lower_kernel_to_hip
from rocke.core.lower_llvm import _lower_kernel_to_llvm_python
from rocke.core.verify import verify


def _kernel(*, scope="agent", ordering="acquire", max_polls=1000):
    b = IRBuilder("flag_wait_probe")
    b.kernel.attrs["max_workgroup_size"] = 64
    flags = b.param("flags", PtrType(I32, "global"))
    seen = b.global_flag_wait_ge_bounded(
        flags,
        b.const_i32(0),
        b.const_i32(2),
        b.const_i32(max_polls),
        scope=scope,
        ordering=ordering,
    )
    b.global_store(flags, b.const_i32(1), seen)
    return b


def test_builder_refuses_bad_operands_and_attrs():
    b = IRBuilder("refuse")
    flags = b.param("flags", PtrType(I32, "global"))
    one = b.const_i32(1)
    with pytest.raises(ValueError, match="scope"):
        b.global_flag_wait_ge_bounded(flags, one, one, one, scope="galaxy")
    with pytest.raises(ValueError, match="ordering"):
        b.global_flag_wait_ge_bounded(flags, one, one, one, ordering="release")
    with pytest.raises(ValueError, match="i32 max_polls"):
        b.global_flag_wait_ge_bounded(flags, one, one, b.const_f32(1.0))
    with pytest.raises(ValueError, match="atomic scope"):
        b.global_atomic_add(flags, one, one, scope="galaxy")


@pytest.mark.parametrize("max_polls", [0, -3])
def test_builder_refuses_a_non_positive_constant_max_polls(max_polls):
    b = IRBuilder("refuse_polls")
    flags = b.param("flags", PtrType(I32, "global"))
    one = b.const_i32(1)
    with pytest.raises(ValueError, match="constant max_polls must be >= 1"):
        b.global_flag_wait_ge_bounded(flags, one, one, b.const_i32(max_polls))


def test_builder_accepts_one_poll_and_a_runtime_max_polls():
    b = IRBuilder("accept_polls")
    flags = b.param("flags", PtrType(I32, "global"))
    polls = b.param("polls", I32)  # a runtime value <= 0 still polls once
    one = b.const_i32(1)
    b.global_flag_wait_ge_bounded(flags, one, one, b.const_i32(1))
    b.global_flag_wait_ge_bounded(flags, one, one, polls)


@pytest.mark.parametrize("ordering", ["release", "acq_rel", "relaxed", ""])
def test_builder_refuses_orderings_a_load_cannot_carry(ordering):
    b = IRBuilder("refuse_ordering")
    flags = b.param("flags", PtrType(I32, "global"))
    one = b.const_i32(1)
    with pytest.raises(ValueError, match="ordering"):
        b.global_flag_wait_ge_bounded(flags, one, one, one, ordering=ordering)


@pytest.mark.parametrize("ordering", ["release", "acq_rel", "relaxed"])
def test_lowerers_refuse_an_invalid_ordering_on_unverified_ir(ordering):
    """Hand-edited / deserialized IR never saw the builder or the verifier."""
    b = _kernel()
    op = next(
        o for o in b.kernel.body.ops if o.name == "memref.global_flag_wait_ge_bounded"
    )
    op.attrs["ordering"] = ordering
    with pytest.raises(ValueError, match="unknown ordering"):
        _lower_kernel_to_llvm_python(b.kernel, arch="gfx950")
    with pytest.raises(ValueError, match="unknown ordering"):
        lower_kernel_to_hip(b.kernel)
    op.attrs.pop("ordering")
    with pytest.raises(ValueError, match="ordering attribute missing"):
        _lower_kernel_to_llvm_python(b.kernel, arch="gfx950")
    with pytest.raises(ValueError, match="ordering attribute missing"):
        lower_kernel_to_hip(b.kernel)


def test_seq_cst_is_kept_by_both_lowerers():
    k = _kernel(ordering="seq_cst").kernel
    assert not [d for d in verify(k) if d.severity == "error"]
    ll = _lower_kernel_to_llvm_python(k, arch="gfx950")
    assert 'syncscope("agent") seq_cst' in ll
    assert "__ATOMIC_SEQ_CST" in lower_kernel_to_hip(k)


@pytest.mark.parametrize("max_polls", [1, 7])
def test_one_poll_budget_is_the_same_in_both_lowerers(max_polls):
    k = _kernel(max_polls=max_polls).kernel
    ll = _lower_kernel_to_llvm_python(k, arch="gfx950")
    # the load precedes the budget compare, so a budget of 1 is exactly one poll
    assert ll.index("load atomic i32") < ll.index(f"icmp sge i32 %poll.next")
    assert re.search(rf"icmp sge i32 %\S+, {max_polls}\b", ll)
    src = lower_kernel_to_hip(k)
    # same shape in HIP: load first, then ``flag >= expect || ++i >= max_polls``
    assert re.search(
        r"__hip_atomic_load\(.*\); if \(.*\|\| \+\+\w+ >= \w+\) break;", src
    )


def test_verifier_flags_a_wrong_arity_and_a_bad_ordering():
    b = _kernel()
    op = next(
        o for o in b.kernel.body.ops if o.name == "memref.global_flag_wait_ge_bounded"
    )
    assert not [d for d in verify(b.kernel) if d.severity == "error"]
    op.attrs["ordering"] = "release"
    assert any("unknown ordering" in d.message for d in verify(b.kernel))
    op.attrs["ordering"] = "acquire"
    op.operands.pop()
    assert any("expected 4 operands" in d.message for d in verify(b.kernel))
    # the result count is checked on its own, with the operands intact
    b = _kernel()
    op = next(
        o for o in b.kernel.body.ops if o.name == "memref.global_flag_wait_ge_bounded"
    )
    results = list(op.results)
    op.results.clear()
    assert any(
        "4 operands / 1 result, got 4 / 0" in d.message for d in verify(b.kernel)
    )
    op.results.extend(results + results)
    assert any(
        "4 operands / 1 result, got 4 / 2" in d.message for d in verify(b.kernel)
    )


def test_llvm_text_is_a_bounded_acquire_loop_at_the_scope():
    ll = _lower_kernel_to_llvm_python(_kernel(scope="workgroup").kernel, arch="gfx950")
    assert "load atomic i32, ptr addrspace(1)" in ll
    assert 'syncscope("workgroup") acquire' in ll
    assert "icmp sge i32" in ll
    # budget term: ``poll.next >= max_polls`` (the 1000 passed by ``_kernel``),
    # and the loop stops on the flag or the budget
    assert re.search(r"icmp sge i32 %\S+, 1000\b", ll)
    assert re.search(r"= or i1 %\S+, %\S+", ll)
    assert re.search(r"poll\S* = phi i32 \[ 0, %", ll)


def test_hip_text_polls_at_least_once_for_every_max_polls():
    src = lower_kernel_to_hip(_kernel(scope="system", ordering="monotonic").kernel)
    assert "__ATOMIC_RELAXED" in src and "__HIP_MEMORY_SCOPE_SYSTEM" in src
    # load first, then test the flag and the poll budget: the body runs once even
    # when the budget is zero, like the LLVM loop.
    assert "for (int " in src and ";;)" in src and "++" in src


def test_scoped_atomic_add_lowers_with_its_scope():
    b = IRBuilder("scoped_atomic")
    b.kernel.attrs["max_workgroup_size"] = 64
    p = b.param("p", PtrType(I32, "global"))
    b.global_atomic_add(p, b.const_i32(0), b.const_i32(1), scope="agent")
    b.global_atomic_add(p, b.const_i32(1), b.const_i32(1))
    ll = _lower_kernel_to_llvm_python(b.kernel, arch="gfx950")
    assert "atomicrmw add" in ll and 'syncscope("agent")' in ll
    assert "__HIP_MEMORY_SCOPE_AGENT" in lower_kernel_to_hip(b.kernel)
