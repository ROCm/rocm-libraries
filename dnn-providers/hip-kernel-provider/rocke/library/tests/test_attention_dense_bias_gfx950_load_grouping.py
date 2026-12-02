# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The gfx950 dense kernel's D128 bias loads (128/64 tile) come as one group before QK.

``stride_k`` is a runtime kernarg. On LLVM 20 and 22 the eight ``<4 x float>`` bias
loads of a KV tile were then each serialized behind their own ``s_waitcnt vmcnt(0)``
(8-9 per iteration of the steady loop). The kernel now issues all eight in one group
after the loop's ``vmcnt`` wait and barrier, before QK reads LDS, behind
``sched_barrier(0)`` (``HOIST_BIAS_LOADS`` in ``attention_dense.py``), for the
catalog's 128/64 tile only: the default 256/64 tile measured slower grouped (LLVM 22)
and keeps its loads where they were.

Three guards, one per layer the loss could come back through:

* IR (no compiler): in every KV loop body of the c8192 D128 bias kernel the eight
  loads precede the first ``sched.barrier(i32 0)``, which precedes the first LDS
  load; the kernels that must not change (D64, D128 LSE, ragged, baked shape, the
  default 256/64 tile) get no extra ``sched.barrier(i32 0)``, and the non-grouped x4
  kernels still load after QK.
* ISA (the gate toolchain, LLVM 22 with torch's COMGR, plus ``llvm-objdump``; skips
  otherwise): in the steady loop exactly one ``s_waitcnt`` waits for ``vmcnt(0)``,
  the eight loads precede the first ``ds_read``, and the kernel neither spills nor
  uses scratch. Instruction counts are not asserted. LLVM 23 and 24 were not slow
  before the change and are neutral after it, so they are not asserted either.
* The device numerics are ``test_attention_dense_bias_gfx950_last_tile_gpu.py``.

Without the change the IR guard fails, because the loads and the first
``sched.barrier(i32 0)`` come after QK's LDS reads, and so does the ISA guard, because
the steady loop carries eight ``vmcnt(0)``.
"""

from __future__ import annotations

import re
from dataclasses import replace

import pytest

from kernels.gfx950.attention_dense import (
    Gfx950AttentionDenseSpec,
    build_attention_dense,
    supports_attention_dense,
)

from . import _attention_bwd_resources as R
from ._compiler_test_utils import require_tools_or_skip

# The catalog candidate gfx950_dense_qbminor at the c8192 cohort shape: bf16 D128
# GQA-8, causal, the 128/64 tile hipDNN ships the bias at, runtime shape (one binary
# serves it).
_C8192 = Gfx950AttentionDenseSpec(
    batch=1,
    seqlen_q=8192,
    seqlen_kv=8192,
    num_query_heads=32,
    num_kv_heads=4,
    head_size=128,
    causal=True,
    dtype="bf16",
    block_m=128,
    block_n=64,
    nonpersist_decode="qb_minor",
    use_additive_bias=True,
)

# D128 bias kernels at the 128/64 tile whose KV loop bodies carry the grouped loads (all
# runtime-shape, non-ragged, non-LSE). Each loop phase of the body goes through the same
# emitter.
_GROUPED = {
    "c8192": {},
    "b2": {"batch": 2, "seqlen_q": 2048, "seqlen_kv": 2048},
    "noncausal": {"causal": False, "seqlen_q": 4096, "seqlen_kv": 4096},
    "sq_ne_skv": {"causal": False, "seqlen_q": 2048, "seqlen_kv": 4096},
    "fp16": {"dtype": "fp16", "seqlen_q": 4096, "seqlen_kv": 4096},
    "window": {"sliding_window": 128},
}

# Kernels the grouping must leave alone, and whether the bias there uses x4 loads:
# D64 (any dtype), D128 with LSE (scalar loads: the x4 form spills it), the ragged
# body (masked scalar loads), a baked shape (bottom-right with Sq != Skv), and the
# default 256/64 tile of the library dispatch (the golden ``bias_sq512``), runtime
# shape and D128 like the grouped kernels.
_UNTOUCHED = {
    "d128_default_tile_256_64": ({"block_m": 256}, True),
    "d128_default_tile_256_64_auto_decode": (
        {
            "block_m": 256,
            "nonpersist_decode": "auto",
            "seqlen_q": 512,
            "seqlen_kv": 512,
        },
        True,
    ),
    "d64_fp16": ({"head_size": 64, "dtype": "fp16"}, True),
    "d64_bf16": ({"head_size": 64}, True),
    "d128_lse": ({"emit_lse": True}, False),
    "d128_ragged": ({"seqlen_q": 8155, "seqlen_kv": 8155, "ragged": True}, False),
    "d128_baked_bottom_right": (
        {"seqlen_q": 4096, "seqlen_kv": 8192, "causal_bottom_right": True},
        True,
    ),
}

_BARRIER0 = "call void @llvm.amdgcn.sched.barrier(i32 0)"
_X4_GLOBAL = re.compile(r"= load <4 x float>, ptr addrspace\(1\)")
_LDS_LOAD = re.compile(r"= load [^\n]*ptr addrspace\(3\)")
_LABEL = re.compile(r"^([A-Za-z_][\w.]*):[ \t]*$", re.M)


def _spec(**kw) -> Gfx950AttentionDenseSpec:
    spec = replace(_C8192, **kw)
    ok, why = supports_attention_dense(spec, arch="gfx950")
    assert ok, why
    return spec


def _llvm(spec) -> str:
    from rocke.core.lower_llvm import _lower_kernel_to_llvm_python

    return _lower_kernel_to_llvm_python(
        build_attention_dense(spec, arch="gfx950"),
        arch="gfx950",
        llvm_flavor="llvm22",
    )


def _blocks(ll: str) -> dict[str, list[str]]:
    """The function's basic blocks by label, as lists of lines."""
    parts = _LABEL.split(ll)
    return {parts[i]: parts[i + 1].splitlines() for i in range(1, len(parts) - 1, 2)}


def _first(lines, needle) -> int | None:
    """Index of the first line containing the string ``needle`` or matching the
    compiled regex ``needle``."""
    for i, line in enumerate(lines):
        if needle.search(line) if isinstance(needle, re.Pattern) else needle in line:
            return i
    return None


def _positions(lines, pattern: re.Pattern) -> list[int]:
    return [i for i, line in enumerate(lines) if pattern.search(line)]


def _loop_bodies_with_bias_loads(ll: str) -> list[list[str]]:
    return [
        lines
        for label, lines in _blocks(ll).items()
        if label.startswith("for.body") and _positions(lines, _X4_GLOBAL)
    ]


@pytest.mark.parametrize("mode", list(_GROUPED))
def test_the_kv_loop_issues_its_bias_loads_as_one_group_before_qk(mode):
    spec = _spec(**_GROUPED[mode])
    assert spec.runtime_shape and not spec.ragged and spec.head_size == 128
    group = spec.block_n // 32 * 4
    bodies = _loop_bodies_with_bias_loads(_llvm(spec))
    assert bodies, "no KV loop body loads the bias"
    for lines in bodies:
        loads = _positions(lines, _X4_GLOBAL)
        barrier = _first(lines, _BARRIER0)
        lds = _first(lines, _LDS_LOAD)
        # Exactly one group of N_SUB * 4 loads per tile, all ahead of the fence, and
        # the fence ahead of the first LDS read of QK.
        assert len(loads) == group
        assert barrier is not None and lds is not None
        assert loads[-1] < barrier < lds


def test_c8192_has_one_group_per_loop_body_and_one_in_the_prologue():
    """No other bias load is in the kernel: two loop bodies (the steady one and the
    causal diagonal's) and the prologue's tile 0."""
    spec = _spec()
    ll = _llvm(spec)
    bodies = _loop_bodies_with_bias_loads(ll)
    assert len(bodies) == 2
    group = spec.block_n // 32 * 4
    assert len(_X4_GLOBAL.findall(ll)) == group * (len(bodies) + 1)
    prologue = _blocks(ll)["entry"]
    loads = _positions(prologue, _X4_GLOBAL)
    barrier = _first(prologue, _BARRIER0)
    assert len(loads) == group
    assert barrier is not None and loads[-1] < barrier


@pytest.mark.parametrize("mode", list(_UNTOUCHED))
def test_other_kernels_get_no_bias_load_fence(mode):
    """The fence count is the bias-off kernel's (the PV fence's), and where the bias
    is read with x4 loads they still come after QK reads LDS."""
    kw, x4 = _UNTOUCHED[mode]
    spec = _spec(**kw)
    assert spec.use_additive_bias
    ll = _llvm(spec)
    assert ll.count(_BARRIER0) == _llvm(replace(spec, use_additive_bias=False)).count(
        _BARRIER0
    )
    bodies = _loop_bodies_with_bias_loads(ll)
    assert bool(bodies) == x4
    for lines in bodies:
        assert _first(lines, _LDS_LOAD) < _positions(lines, _X4_GLOBAL)[0]


def test_bias_off_has_no_bias_loads_to_group():
    assert not _X4_GLOBAL.search(_llvm(replace(_spec(), use_additive_bias=False)))


# --------------------------------------------------------------------------- ISA
def _steady_loop(instrs, group):
    """The steady loop: of the back-edge loops with an MFMA and ``group``
    ``global_load_dwordx4`` (the bias loads: the K/V DMA is another opcode), the one
    with the fewest ``v_cndmask`` (no causal mask; the diagonal loop has more), ties
    to the longer. Its instructions."""
    best = None
    for lp in R.find_loops(instrs):
        body = list(lp.instructions(instrs))
        mn = [i.mnemonic for i in body]
        if (
            not any(R._is_mfma(m) for m in mn)
            or mn.count("global_load_dwordx4") != group
        ):
            continue
        key = (sum(m.startswith("v_cndmask") for m in mn), -len(body))
        if best is None or key < best[0]:
            best = (key, body)
    assert best is not None, "no loop with an MFMA and the bias loads"
    return best[1]


def test_the_steady_loop_waits_for_its_bias_loads_once():
    gap = R.gate_toolchain_gap("gfx950")
    if gap is not None:
        pytest.skip(
            f"the ISA guard is the gate toolchain's (LLVM 22, torch COMGR): {gap}"
        )
    if R.find_objdump() is None:
        require_tools_or_skip("llvm-objdump not found")
    spec = _spec()
    art = R.compile_or_skip(
        build_attention_dense(spec, arch="gfx950"), arch="gfx950", backend="python"
    )
    res = R.read_code_object_resources(art.hsaco, arch="gfx950")
    assert res.vgpr_spill == 0 and res.scratch_bytes == 0
    try:
        text = R.disassemble(art.hsaco, arch="gfx950")
    except FileNotFoundError as exc:  # the ISA probe module is not where ctest says
        require_tools_or_skip(str(exc))
    instrs = R.parse_disassembly(text)
    if not instrs:
        # The first llvm-objdump on PATH may predate gfx950 and print nothing.
        require_tools_or_skip(
            f"{R.find_objdump()} did not disassemble the gfx950 code object "
            "(set LLVM_OBJDUMP to the ROCm one)"
        )
    group = spec.block_n // 32 * 4
    body = _steady_loop(instrs, group)
    waits0 = [i for i in body if i.mnemonic == "s_waitcnt" and "vmcnt(0)" in i.operands]
    assert len(waits0) == 1, [f"{i.addr:#x} {i.operands}" for i in waits0]
    loads = [k for k, i in enumerate(body) if i.mnemonic == "global_load_dwordx4"]
    first_lds_read = next(
        k for k, i in enumerate(body) if i.mnemonic.startswith("ds_read")
    )
    assert loads[-1] < first_lds_read
