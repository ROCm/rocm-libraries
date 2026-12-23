# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The longest-first q-block order knob of the tiled-2D prefill kernels (host only).

``use_qblock_reverse`` changes which q-block a workgroup takes, nothing else, so
a comparison of the knob on and off is only meaningful if (a) the two resolve to
different binaries, (b) the knob changes the kernel by the one remap, and (c) the
launch grid it relies on is the one the launcher sizes.
"""

import dataclasses

import kernels.common.attention_unified as au
import pytest
from dispatch.attention import (
    AttentionRequest,
    attention_problem,
    tuning_spec_with_knobs,
)
from dispatch.attention.common import DEFAULT_OFF_KERNEL_OPTIONS
from dispatch.attention.gfx942_unified import GFX942_TUNING_VARIANTS
from dispatch.attention.gfx950_unified import GFX950_TUNING_VARIANTS
from dispatch.attention.unified_rules import iter_tuning_specs
from kernels.common.attention_unified import UnifiedAttentionProblem
from rocke.core.ir_serialize import canonicalize

_NARROW = "{arch}_u2d_narrow_nw1_mw16_t1xb_llvm"
# The gfx942 4-wave GQA builders: the D256 lean body, and the D128 fold and
# non-fold bodies.
_GQA_BUILDERS = "gfx942_u2d_gfx942_4warp_nw1_mw32_t64_llvm"

_GQA_128 = dict(nhead_q=32, nhead_k=8, hdim_q=128, hdim_v=128, dtype="bf16")
_SEQ = 4096

# name -> (arch, spec_id, request fields, knobs of the control, grid axis that
# carries the q-block). The GQA builders are the D256 lean body, the D128
# sliding-window head-fold body (32-token q-blocks) and the D128 non-fold body.
_ROUTES = {
    "gfx942_main": ("gfx942", _NARROW.format(arch="gfx942"), _GQA_128, {}, "y"),
    "gfx942_main_q_major": (
        "gfx942",
        _NARROW.format(arch="gfx942"),
        _GQA_128,
        {"use_q_major_grid": True},
        "x",
    ),
    "gfx942_gqa_d256": (
        "gfx942",
        _GQA_BUILDERS,
        dict(nhead_q=16, nhead_k=2, hdim_q=256, hdim_v=256, dtype="bf16"),
        {},
        "y",
    ),
    "gfx942_gqa_fold": (
        "gfx942",
        _GQA_BUILDERS,
        dict(_GQA_128, sliding_window=4096),
        {},
        "y",
    ),
    "gfx942_gqa_non_fold": ("gfx942", _GQA_BUILDERS, _GQA_128, {}, "y"),
    "gfx950_main": ("gfx950", _NARROW.format(arch="gfx950"), _GQA_128, {}, "y"),
}


def _request(arch, fields):
    return AttentionRequest(
        batch=1,
        seqlen_q=_SEQ,
        seqlen_k=_SEQ,
        arch=arch,
        mask_type=1,  # causal
        **fields,
    )


# The routes whose kernels can emit the LSE output: the gfx942 4-wave builders
# refuse it (the dispatcher raises before a kernel is built), so only the main
# tiled-2D routes have an LSE kernel to carry the order.
_LSE_ROUTES = ["gfx942_main", "gfx942_main_q_major", "gfx950_main"]


def _arms(route, emit_lse=False):
    """The request, and the control and treatment tuning specs of ``route``: the
    treatment is the control with only the order knob added."""
    arch, spec_id, fields, knobs, _axis = _ROUTES[route]
    req = _request(arch, {**fields, "emit_lse": True} if emit_lse else fields)
    control = tuning_spec_with_knobs(req, spec_id, knobs)
    treatment = tuning_spec_with_knobs(
        req, spec_id, {**knobs, "use_qblock_reverse": True}
    )
    return req, control, treatment


@pytest.mark.parametrize("route", sorted(_ROUTES))
def test_knob_on_resolves_to_a_distinct_kernel(route):
    """A cache alias (both arms launching one binary) would make every on/off
    comparison vacuous: the two arms must differ in kernel name, launcher cache
    key, spec identity and tuning id, and in nothing else the launcher reads."""
    req, control, treatment = _arms(route)
    assert control.kernel_spec.use_qblock_reverse is False
    assert treatment.kernel_spec == dataclasses.replace(
        control.kernel_spec, use_qblock_reverse=True
    )
    assert control.builder_kind == treatment.builder_kind
    assert treatment.kernel_name() == control.kernel_name() + "_qrev"
    assert treatment.cache_key() != control.cache_key()
    assert treatment.identity() != control.identity()
    assert treatment.tuning_id != control.tuning_id
    problem = attention_problem(req)
    assert treatment.launch_grid(problem) == control.launch_grid(problem)
    assert treatment.launch_block() == control.launch_block()


@pytest.mark.parametrize("route", ["gfx942_main", "gfx942_gqa_d256"])
def test_knob_off_leaves_the_gfx942_identities_as_stored(route):
    """The gfx942 specs gained a field after their tuning ids were stored: while
    it is off it stays out of the cache key and the defaults fingerprint, so
    every stored id and spec hash keeps resolving. (gfx950's own field predates
    this and is part of its keys.)"""
    _req, control, treatment = _arms(route)
    assert "use_qblock_reverse" in DEFAULT_OFF_KERNEL_OPTIONS["gfx942"]
    off_fields = {name for name, _ in control.cache_key()[4]}
    on_fields = {name for name, _ in treatment.cache_key()[4]}
    assert "use_qblock_reverse" not in off_fields
    assert on_fields - off_fields == {"use_qblock_reverse"}


def test_gfx950_keeps_the_knob_in_its_keys():
    _req, control, _treatment = _arms("gfx950_main")
    assert "use_qblock_reverse" not in DEFAULT_OFF_KERNEL_OPTIONS.get("gfx950", ())
    assert "use_qblock_reverse" in {name for name, _ in control.cache_key()[4]}


_REMAP_OPS = (
    "memref.global_load_typed",  # total_q = cu_q[num_seqs]
    "arith.constant",  # block_q
    "arith.div",
    "arith.add",  # + num_seqs: the grid's q-block extent
    "arith.constant",  # 1
    "arith.sub",
    "arith.sub",  # extent - 1 - row
    "arith.constant",  # 0
    "arith.cmp",  # a row past the extent would map below 0 ...
    "arith.select",  # ... and keeps its own index instead
)


def _find_remap(kernel):
    """Index of the one remap among the kernel's top-level ops."""
    ops = kernel.body.ops
    names = tuple(op.name for op in ops)
    starts = [
        i
        for i in range(len(ops) - len(_REMAP_OPS) + 1)
        if names[i : i + len(_REMAP_OPS)] == _REMAP_OPS
        and ops[i].operands[0].name == "%query_start_len_ptr"
        and ops[i].operands[1].name == "%num_seqs"
    ]
    assert len(starts) == 1, f"expected one q-block remap, found {len(starts)}"
    return starts[0]


def _replace_uses(ops, old, new):
    for op in ops:
        op.operands = [new if v is old else v for v in op.operands]
        for region in op.regions:
            _replace_uses(region.ops, old, new)


@pytest.mark.parametrize(
    "route, emit_lse",
    [(route, False) for route in sorted(_ROUTES)]
    + [(route, True) for route in _LSE_ROUTES],
)
def test_knob_on_adds_only_the_remap(route, emit_lse):
    """Dropping the remap and reading the grid row directly gives back the knob-off
    kernel exactly: no change anywhere else, the KV loop included. The remap
    reads the grid's q-block axis, divides by the q-block size the launcher
    sizes the grid with, and sits before the sequence search. The LSE arms cover
    production's default order for a D128 request that asks for the LSE output:
    the order must not touch the LSE epilogue."""
    _arch, _spec_id, _fields, _knobs, axis = _ROUTES[route]
    req, control, treatment = _arms(route, emit_lse)
    assert control.kernel_spec.emit_lse is emit_lse
    assert treatment.kernel_spec.emit_lse is emit_lse
    off = control.build()
    on = treatment.build()
    assert on.name != off.name and "qrev" in on.name

    start = _find_remap(on)
    ops = on.body.ops
    remap = ops[start : start + len(_REMAP_OPS)]
    row = remap[-1].operands[1]
    assert row.op.name == "gpu.block_id" and row.op.attrs["axis"] == axis

    # A row past the grid's extent (a launch padded beyond cu_q[num_seqs]) must keep
    # its own index: mapped below zero it would decode as sequence -1 and read and
    # write out of bounds, where the ascending order returns early.
    reversed_idx, zero_cmp, guard = remap[-4], remap[-2], remap[-1]
    assert zero_cmp.attrs["pred"] == "lt"
    assert list(zero_cmp.operands) == [reversed_idx.results[0], remap[-3].results[0]]
    assert remap[-3].attrs["value"] == 0
    assert list(guard.operands) == [
        zero_cmp.results[0],
        row,
        reversed_idx.results[0],
    ]

    # The grid is (kv heads, q-blocks), or transposed with the q-block axis
    # first; its q-block extent is total_q // block_q + num_seqs, so the divisor
    # must be the block_q the extent was sized with.
    problem = attention_problem(req)
    grid = treatment.launch_grid(problem)
    extent = grid[0] if axis == "x" else grid[1]
    block_q = remap[1].attrs["value"]
    assert extent == problem.total_q // block_q + problem.num_seqs

    # Before the first loop, i.e. before the sequence search that consumes it.
    first_loop = next(i for i, op in enumerate(ops) if op.name == "scf.for")
    assert start + len(_REMAP_OPS) <= first_loop

    _replace_uses(ops, remap[-1].results[0], row)
    del ops[start : start + len(_REMAP_OPS)]
    # The kernel name differs by the tag; the canonical form renumbers SSA names.
    on.name = off.name
    assert canonicalize(on) == canonicalize(off)


def test_the_gqa_builders_refuse_the_lse_output_that_the_order_test_skips():
    """The LSE arms of the remap test name the main routes only: a 4-wave route
    has no LSE kernel to test, so the dispatcher must refuse one."""
    req = _request("gfx942", {**_GQA_128, "emit_lse": True})
    with pytest.raises(ValueError):
        tuning_spec_with_knobs(req, _GQA_BUILDERS, {"use_qblock_reverse": True})


def test_the_gqa_builders_take_the_order_knob_and_no_other():
    """The gfx942 GQA builders read one knob: it must be reachable through the
    factory (else the knob can never be compared there) and nothing else may
    open up on a builder that ignores it."""
    req = _request("gfx942", _GQA_128)
    spec = tuning_spec_with_knobs(req, _GQA_BUILDERS, {"use_qblock_reverse": True})
    assert spec.builder_kind == "gfx942_4warp_gqa"
    assert spec.kernel_spec.use_qblock_reverse is True
    with pytest.raises(ValueError):
        tuning_spec_with_knobs(req, _GQA_BUILDERS, {"use_q_major_grid": True})


# ---------------------------------------------------------------------------
# The default order of the production selectors
# ---------------------------------------------------------------------------


def _prod_problem(hq, hk, seq, *, head_size=128, num_seqs=1, **kw):
    return UnifiedAttentionProblem(
        total_q=seq * num_seqs,
        num_seqs=num_seqs,
        num_query_heads=hq,
        num_kv_heads=hk,
        head_size=head_size,
        block_size=16,
        max_seqlen_q=seq,
        max_seqlen_k=kw.pop("max_seqlen_k", seq),
        dtype=kw.pop("dtype", "bf16"),
        **kw,
    )


# id -> (arch, problem, default order). The off rows are one clause away from an on row.
_DEFAULTS = {
    "gfx942_bf16_gqa": ("gfx942", _prod_problem(32, 8, 4096), True),
    "gfx942_bf16_mha": ("gfx942", _prod_problem(32, 32, 4096), True),
    "gfx942_bf16_batched": ("gfx942", _prod_problem(32, 8, 2048, num_seqs=4), True),
    "gfx942_fp16": ("gfx942", _prod_problem(32, 8, 4096, dtype="fp16"), True),
    "gfx942_d256_lean": ("gfx942", _prod_problem(16, 2, 8192, head_size=256), True),
    "gfx950_bf16_gqa": ("gfx950", _prod_problem(32, 8, 4096), True),
    "gfx950_fp16": ("gfx950", _prod_problem(32, 8, 4096, dtype="fp16"), True),
    # The grid fits one resident wave: nothing to gain.
    "gfx942_one_wave": ("gfx942", _prod_problem(32, 8, 1024), False),
    "gfx942_d256_one_wave": (
        "gfx942",
        _prod_problem(16, 2, 4096, head_size=256),
        False,
    ),
    "gfx950_one_wave": ("gfx950", _prod_problem(32, 8, 1024), False),
    # Chunked prefill (q shorter than kv) was not timed.
    "gfx942_chunked_prefill": (
        "gfx942",
        _prod_problem(32, 8, 4096, max_seqlen_k=8192),
        False,
    ),
    "gfx950_chunked_prefill": (
        "gfx950",
        _prod_problem(32, 8, 4096, max_seqlen_k=8192),
        False,
    ),
    # Sliding window keeps the ascending order.
    "gfx942_window": ("gfx942", _prod_problem(32, 8, 8192, sliding_window=4096), False),
    "gfx950_window": ("gfx950", _prod_problem(32, 8, 8192, sliding_window=4096), False),
    "gfx942_sinks": ("gfx942", _prod_problem(32, 8, 4096, use_sinks=True), False),
    "gfx942_softcap": ("gfx942", _prod_problem(32, 8, 4096, softcap=30.0), False),
    "gfx942_alibi": ("gfx942", _prod_problem(32, 8, 4096, use_alibi=True), False),
    "gfx950_softcap": ("gfx950", _prod_problem(32, 8, 4096, softcap=30.0), False),
    "gfx942_not_causal": ("gfx942", _prod_problem(32, 8, 4096, right_bound=-1), False),
    "gfx950_not_causal": ("gfx950", _prod_problem(32, 8, 4096, right_bound=-1), False),
    "gfx942_decode": ("gfx942", _prod_problem(32, 8, 1, num_seqs=4096), False),
    # The bound is strict: a grid of exactly two workgroups per CU of the full
    # part stays ascending, one q-block row more turns the order on.
    "gfx942_bound_equal": ("gfx942", _prod_problem(32, 8, 1200), False),
    "gfx942_bound_above": ("gfx942", _prod_problem(32, 8, 1216), True),
    "gfx950_bound_equal": ("gfx950", _prod_problem(32, 8, 2016), False),
    "gfx950_bound_above": ("gfx950", _prod_problem(32, 8, 2048), True),
    "gfx942_d256_bound_equal": (
        "gfx942",
        _prod_problem(16, 2, 4736, head_size=256),
        False,
    ),
    "gfx942_d256_bound_above": (
        "gfx942",
        _prod_problem(16, 2, 4864, head_size=256),
        True,
    ),
    # Asking for the LSE output does not change the cohort: the main routes carry
    # the order with the LSE epilogue (the 4-wave D256 builder refuses LSE, so a
    # D256 LSE request never reaches it and stays ascending on gfx942).
    "gfx942_lse": ("gfx942", _prod_problem(32, 8, 4096, emit_lse=True), True),
    "gfx950_lse": ("gfx950", _prod_problem(32, 8, 4096, emit_lse=True), True),
    "gfx942_d256_lse": (
        "gfx942",
        _prod_problem(16, 2, 8192, head_size=256, emit_lse=True),
        False,
    ),
    "gfx950_fp8": ("gfx950", _prod_problem(32, 8, 4096, use_fp8=True), False),
    "gfx942_d192": ("gfx942", _prod_problem(16, 2, 8192, head_size=192), False),
    "gfx942_d64": ("gfx942", _prod_problem(32, 8, 4096, head_size=64), False),
    # gfx950 D256 bf16 carries the order in its own override stack.
    "gfx950_d256_override": ("gfx950", _prod_problem(16, 2, 8192, head_size=256), None),
}
_DEFAULT_ON = sorted(case for case, (_, _, on) in _DEFAULTS.items() if on)


def _production_order(arch, problem):
    """The order the spec and the cache key resolve for ``problem``."""
    spec = au._tiled_spec_from_problem(problem, arch)
    keyed = au._tiled_cache_key(problem, arch)[-1] == "qrev"
    return spec, keyed


@pytest.mark.parametrize("case", sorted(_DEFAULTS))
def test_production_order_follows_the_cohort(case):
    arch, problem, expected = _DEFAULTS[case]
    spec, keyed = _production_order(arch, problem)
    if expected is None:  # gfx950 D256: on through the overrides, not this selector
        assert spec.use_qblock_reverse is True
        assert au._enable_qblock_reverse(problem, arch) is False
        return
    assert au._enable_qblock_reverse(problem, arch) is expected
    assert spec.use_qblock_reverse is expected
    assert keyed is expected


@pytest.mark.parametrize("case", _DEFAULT_ON)
def test_default_on_and_off_resolve_to_distinct_kernels_and_cache_keys(case):
    """A cache alias (the on and off problems sharing one launcher) would serve
    one binary for both orders. The off arm is the same problem with the kv
    length one clause past the cohort bound (a chunked prefill)."""
    arch, problem, _ = _DEFAULTS[case]
    off = dataclasses.replace(problem, max_seqlen_k=2 * problem.max_seqlen_k)
    spec_on, keyed_on = _production_order(arch, problem)
    spec_off, keyed_off = _production_order(arch, off)
    assert (keyed_on, keyed_off) == (True, False)
    assert spec_on == dataclasses.replace(spec_off, use_qblock_reverse=True)
    assert spec_on.kernel_name() != spec_off.kernel_name()
    assert "qrev" in spec_on.kernel_name()
    assert au._tiled_cache_key(problem, arch) != au._tiled_cache_key(off, arch)


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_cohort_bound_tracks_the_launch_grid(arch):
    """The order turns on exactly when the grid the launcher sizes exceeds two
    workgroups per CU of the full part, across a sweep that crosses the bound."""
    from rocke.helpers.split_k import num_cus

    seen = set()
    for seq in (1024, 1536, 2048, 3072, 4096, 8192):
        for hq, hk in ((32, 8), (32, 32)):
            for dtype in ("bf16", "fp16"):
                for num_seqs in (1, 3):
                    problem = _prod_problem(hq, hk, seq, dtype=dtype, num_seqs=num_seqs)
                    key = au._tiled_cache_key(problem, arch)
                    grid = au._get_2d_launch_meta(problem, key, arch=arch).grid
                    on = au._enable_qblock_reverse(problem, arch)
                    assert on == (grid[0] * grid[1] > 2 * num_cus(arch)), (
                        hq,
                        hk,
                        seq,
                        dtype,
                        num_seqs,
                        grid,
                    )
                    seen.add(on)
    assert seen == {True, False}


def test_cohort_bound_tracks_the_lean_launch_grid():
    """The D256 lean cohort's bound is the grid of the 4-wave launcher."""
    from rocke.helpers.split_k import num_cus

    seen = set()
    for seq in (2048, 4096, 4736, 4864, 8192):
        for num_seqs in (1, 2):
            problem = _prod_problem(16, 2, seq, head_size=256, num_seqs=num_seqs)
            grid = au.gfx942_4warp_launch_grid(problem)
            on = au._enable_qblock_reverse(problem, "gfx942")
            assert on == (grid[0] * grid[1] > 2 * num_cus("gfx942")), (seq, grid)
            seen.add(on)
    assert seen == {True, False}


@pytest.mark.parametrize("arch", ["gfx942", "gfx950"])
def test_selection_does_not_read_the_device_cu_count(arch):
    """Selection is a pure function of (problem, arch): the CU count a caller
    resolved from a live device, or left at the placeholder, does not move it."""
    for case, (case_arch, problem, expected) in _DEFAULTS.items():
        if case_arch != arch or expected is None:
            continue
        for num in (1, 120, 304, 1000):
            replaced = dataclasses.replace(problem, num_cus=num)
            assert au._enable_qblock_reverse(replaced, arch) is expected, case


def test_the_arch_and_dtype_gates_refuse_a_production_cohort_problem():
    """Every other clause of the cohort holds; only the arch (a non-CDNA part, a
    gfx950 sibling the cohort never named) or the dtype (fp32, which has no
    q-block order measurement) differs, and the order stays off."""
    arch, problem, expected = _DEFAULTS["gfx950_bound_above"]
    assert expected is True and au._enable_qblock_reverse(problem, arch)
    for other_arch in ("gfx90a", "gfx1100", "gfx1250"):
        assert au._enable_qblock_reverse(problem, other_arch) is False, other_arch
    for dtype in ("fp32", "int8"):
        replaced = dataclasses.replace(problem, dtype=dtype)
        assert au._enable_qblock_reverse(replaced, arch) is False, dtype


# ---------------------------------------------------------------------------
# The tuning factory reaches the shipped order
# ---------------------------------------------------------------------------

_SWEEP_VARIANTS = {
    "gfx942": GFX942_TUNING_VARIANTS,
    "gfx950": GFX950_TUNING_VARIANTS,
}
_SWEEP_CODEPATHS = [
    ("gfx942", "narrow"),
    ("gfx942", "wide32x8"),
    ("gfx942", "transposed_x8"),
    ("gfx942", "gfx942_4warp"),
    ("gfx950", "narrow"),
    ("gfx950", "wide32"),
    ("gfx950", "transposed32"),
]


@pytest.mark.parametrize("arch, codepath", _SWEEP_CODEPATHS)
def test_production_sweep_carries_the_order_on_every_2d_codepath(arch, codepath):
    """Production ships the order for some problems, so a production sweep (and
    with it a pin chosen from one) must be able to reach it: every 2D codepath
    has a stack that is its baseline with only the order turned on."""
    req = _request(arch, _GQA_128)
    for variant in _SWEEP_VARIANTS[arch]:
        if variant.path != "2d" or variant.codepath != codepath:
            continue
        specs = list(iter_tuning_specs(req, variant, "production"))
        if specs:
            break
    else:
        pytest.fail(f"no {arch} {codepath} variant takes the request")
    baseline = specs[0].kernel_spec
    assert baseline.use_qblock_reverse is False
    ordered = dataclasses.replace(baseline, use_qblock_reverse=True)
    assert [s for s in specs if s.kernel_spec == ordered]
