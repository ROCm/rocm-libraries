# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The C++ gfx950 tiled-2D selector picks the spec the Python selector picks.

``rocke_engine.gfx950_attn_tiled_spec_from_problem`` runs the C++ selector and
its LDS-budget resolver; ``attention_unified._tiled_spec_from_problem`` runs the
Python selector and ``_resolve_lds_budget``. The binding returns the spec fields
the C++ selector sets, and each must equal the Python spec's field of the same
name.

The binding takes a ``UnifiedAttentionProblem`` as a dict. The C++ spec also
carries the gfx942-only fields, which the gfx950 Python spec has not; the
comparison covers every field both specs have
(``test_attention_selector_cpp_parity.py`` pins the two field sets). A
non-bool flag the dataclass refuses, the binding refuses with its ValueError text.

Needs the ``rocke_engine`` binding (a source build with ``-DROCKE_BUILD_PYBIND=ON``
on ``PYTHONPATH``); skipped without it.
"""

from __future__ import annotations

import itertools
from dataclasses import asdict, replace
from typing import NamedTuple
from unittest import mock

import kernels.common.attention_unified as _au
import numpy as np
import pytest
from kernels import UnifiedAttentionProblem
from rocke.tests.bool_flags import bool_flag_refusal
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

rocke_engine = import_or_skip_until("rocke_engine", BUILD_VARIANT)

ARCH = "gfx950"

# The combo cohort: bf16, d64, block size 32, GQA-8, max_seqlen_q > 256.
COMBO = UnifiedAttentionProblem(
    total_q=1024,
    num_seqs=2,
    num_query_heads=64,
    num_kv_heads=8,
    head_size=64,
    block_size=32,
    max_seqlen_q=512,
    max_seqlen_k=4096,
    dtype="bf16",
)


class Geometry(NamedTuple):
    head_size: int
    block_size: int
    num_query_heads: int
    num_kv_heads: int
    num_seqs: int
    max_seqlen_q: int


# The score modifiers each selector gate tests: ALiBi, QQ bias and softcap ride
# the transposed 32x32 path (the combo among them), sinks force its scalar
# state, and every one of them closes the D256 fast route.
SCORE_MODIFIERS = (
    {},
    {"use_alibi": True},
    {"use_qq_bias": True},
    {"softcap": 30.0},
    {"use_sinks": True},
    {"use_sinks": True, "use_alibi": True},
    {"use_alibi": True, "use_qq_bias": True, "softcap": 30.0},
)

# fp8 is a bf16 problem with an fp8 KV cache.
DTYPES = ({"dtype": "bf16"}, {"dtype": "fp16"}, {"dtype": "bf16", "use_fp8": True})

SLIDING_WINDOWS = (0, 256)

# One geometry per selector cohort and its nearest boundary.
COMPACT_GEOMETRIES = (
    Geometry(64, 32, 64, 8, 2, 512),  # combo
    Geometry(64, 32, 32, 4, 2, 512),  # combo, other GQA-8 head counts
    Geometry(64, 32, 64, 8, 2, 256),  # combo boundary: max_seqlen_q <= 256
    Geometry(64, 16, 64, 8, 2, 512),  # multi-batch transposed 32x32
    Geometry(128, 32, 32, 4, 8, 512),  # multi-batch d128
    Geometry(64, 32, 32, 32, 1, 512),  # single-batch combo d64, short
    Geometry(64, 64, 64, 8, 1, 2048),  # single-batch combo d64, long (early V)
    Geometry(128, 16, 64, 8, 1, 512),  # single-batch combo d128, short
    Geometry(128, 64, 32, 32, 1, 2048),  # single-batch combo d128, long
    Geometry(192, 16, 32, 32, 1, 2048),  # single-batch d192
    Geometry(256, 32, 64, 8, 2, 512),  # D256 prefill
    Geometry(256, 64, 64, 8, 8, 1),  # D256 decode, register-PV LDS budget
    Geometry(64, 16, 64, 8, 8, 1),  # decode
    Geometry(128, 32, 16, 4, 2, 64),  # short prefill
)

# Boolean spec fields no compact-grid problem sets, and why.
_CHOICES_THE_GRID_CANNOT_TAKE = {
    "emit_lse": "no grid problem asks for LSE; see the problem-field test",
    "use_additive_bias": "no grid problem has a bias; see the problem-field test",
    "use_fp8_mfma_pv": "no selector sets it, in either engine",
    # Knobs only a tuning spec or a hand-built spec sets; the C++ binding
    # returns them since it carries the whole spec.
    "use_staggered_iter_wait": "no selector sets it, in either engine",
    "use_q_reread": "no selector sets it, in either engine",
    "use_transposed_invariant_hoist": "no selector sets it, in either engine",
    "use_grouped_kv2_softmax": "no selector sets it, in either engine",
    "use_agpr_alloc_zero": "no selector sets it, in either engine",
    "causal_top_left": "no grid problem has a top-left band; see the problem-field test",
    "use_i64_kv_addr": "needs a large num_kv_blocks; see the large-cache test",
    "use_sched_barrier": "needs the V double buffer (d64 only) at d128",
    "use_boundary_tile_mask": (
        "no gfx950 body is adopted; the gfx942 selector is compared in "
        "test_attention_selector_cpp_parity.py"
    ),
}


def _full_geometries():
    """Every head size, block size, head pairing and sequence shape the
    selectors branch on."""
    head_sizes = (64, 128, 192, 256)
    block_sizes = (16, 32, 64)
    head_pairs = ((64, 8), (32, 32), (16, 4), (32, 4))
    seq_shapes = tuple(itertools.product((1, 2, 8), (1, 64, 257, 512, 2048)))
    for head_size, block_size, heads, seqs in itertools.product(
        head_sizes, block_sizes, head_pairs, seq_shapes
    ):
        yield Geometry(head_size, block_size, *heads, *seqs)


def _problems(geometries):
    """Each geometry crossed with every dtype, window and score modifier."""
    for geometry, dtype, window, modifier in itertools.product(
        geometries, DTYPES, SLIDING_WINDOWS, SCORE_MODIFIERS
    ):
        yield replace(
            COMBO,
            total_q=geometry.num_seqs * geometry.max_seqlen_q,
            sliding_window=window,
            **geometry._asdict(),
            **dtype,
            **modifier,
        )


def _python_spec(problem: UnifiedAttentionProblem) -> dict:
    # The selector resolves the arch through this module handle; pin it so the
    # host's GPU does not leak into the selection.
    with mock.patch.object(_au, "_resolve_attention_arch", return_value=ARCH):
        return asdict(_au._tiled_spec_from_problem(problem, ARCH))


def _cpp_spec(problem: UnifiedAttentionProblem) -> dict:
    return rocke_engine.gfx950_attn_tiled_spec_from_problem(asdict(problem), ARCH)


def _normalized(value):
    return list(value) if isinstance(value, tuple) else value


def _differing_fields(python_spec: dict, cpp_spec: dict) -> dict:
    """``{field: (python, cpp)}`` for every field both specs carry that they
    set to different values."""
    return {
        name: (python_spec[name], value)
        for name, value in cpp_spec.items()
        if name in python_spec and _normalized(python_spec[name]) != _normalized(value)
    }


def _check_parity(problems) -> dict:
    """Assert C++ / Python spec parity over ``problems``; return the Python
    specs, keyed by problem, for coverage checks."""
    unexpected, python_specs = [], {}
    for problem in problems:
        python_spec = _python_spec(problem)
        differences = _differing_fields(python_spec, _cpp_spec(problem))
        python_specs[problem] = python_spec
        if differences:
            unexpected.append((problem, differences))
    assert not unexpected, (
        f"{len(unexpected)} problems where the C++ selector picks another spec; "
        f"first: {unexpected[0]}"
    )
    return python_specs


def test_compact_grid_matches_python():
    """Every selector cohort crossed with each dtype, window and score modifier
    (a few hundred problems), the D256 fast route among them."""
    python_specs = _check_parity(_problems(COMPACT_GEOMETRIES))
    # The grid must reach the routes it claims to cover: each boolean choice
    # the C++ selector makes is taken both ways, and the biased transposed
    # 32x32 cohort and the D256 fast route are both present.
    shared_fields = _python_spec(COMBO).keys()
    for name, value in _cpp_spec(COMBO).items():
        if (
            isinstance(value, bool)
            and name in shared_fields
            and name not in _CHOICES_THE_GRID_CANNOT_TAKE
        ):
            taken = {spec[name] for spec in python_specs.values()}
            assert taken == {False, True}, f"{name} is always {taken}"
    assert any(
        spec["use_transposed_qk_32x32"] and problem.use_alibi
        for problem, spec in python_specs.items()
    )
    assert any(_au._d256_gfx950_fast(problem, ARCH) for problem in python_specs)


def test_large_kv_cache_takes_i64_addressing_in_both():
    """A paged KV cache past the i32 buffer range switches both selectors to
    i64 addressing; below it neither does."""
    small_cache = replace(COMBO, num_kv_blocks=64)
    large_cache = replace(COMBO, num_kv_blocks=1 << 16)  # 2 GiB of bf16 K
    _check_parity((small_cache, large_cache))
    assert not _cpp_spec(small_cache)["use_i64_kv_addr"]
    assert _cpp_spec(large_cache)["use_i64_kv_addr"]


@pytest.mark.exhaustive
def test_full_grid_matches_python():
    """The full cross product of head size, block size, head pairing,
    sequence shape, dtype, window and score modifier (about 30,000 problems)."""
    _check_parity(_problems(_full_geometries()))


@pytest.mark.parametrize(
    "field, value",
    [
        ("use_additive_bias", True),
        ("emit_lse", True),
        ("causal_top_left", True),
        ("right_bound", -1),
        ("right_bound", 7),
        ("waves_per_eu", 3),
    ],
)
def test_problem_fields_that_change_the_spec_reach_the_cpp_selector(field, value):
    """Each of these changes the Python spec, so a C++ selector that dropped
    one would hand back a different kernel without saying so."""
    problem = replace(COMBO, **{field: value})
    assert _python_spec(problem) != _python_spec(COMBO)
    _check_parity((problem,))


@pytest.mark.parametrize("flag", ["emit_lse", "use_additive_bias"])
@pytest.mark.parametrize("bad", ["false", 1, None, np.bool_(True)])
def test_binding_refuses_a_non_bool_problem_flag_like_python(flag, bad):
    """The problem refuses a non-bool flag; the binding, reading the same dict,
    refuses it with the same text rather than read ``1`` as true."""
    with pytest.raises(ValueError) as python_refusal:
        replace(COMBO, **{flag: bad})
    assert str(python_refusal.value) == bool_flag_refusal(
        flag, bad, what="UnifiedAttentionProblem"
    )
    with pytest.raises(ValueError) as cpp_refusal:
        rocke_engine.gfx950_attn_tiled_spec_from_problem(
            {**asdict(COMBO), flag: bad}, ARCH
        )
    assert str(cpp_refusal.value) == str(python_refusal.value)
