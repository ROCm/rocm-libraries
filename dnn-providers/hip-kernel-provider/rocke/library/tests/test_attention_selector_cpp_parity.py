# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The C++ unified-attention tiled selectors agree with Python.

Two levels:

* Every public C++ tiled-2D selector, one by one, against the Python selector of
  the same name, on gfx942, gfx950 and gfx1250. Python's development knobs stay
  unset for the reference; C++ also runs with each one set, since it reads no
  environment (``_python_selector_knobs``).
* The assembled spec (``<arch>_attn_tiled_spec_from_problem``) against
  ``_tiled_spec_from_problem``, on every field both specs carry, and the tiled-3D
  spec (``<arch>_attn_tiled_3d_spec_from_problem``) against
  ``_tiled_3d_spec_from_problem``.

Drift that a C++ port still has to close is listed in ``_KNOWN_SPEC_GAPS``: those
fields are left out of the main comparison, only inside the cohort that drifts,
and a strict xfail per gap checks them on their own. When a port lands, its
xfail passes, strict turns that into a failure, and the gap row and marker go.
"""

from __future__ import annotations

import inspect
import itertools
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import kernels.common.attention_unified as au
import pytest
from kernels.common.attention_unified import UnifiedAttentionProblem
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

from ._python_selector_knobs import (
    KNOB_SETTINGS,
    knob_set,
    knob_setting_id,
    unset_knobs,
)


@pytest.fixture(scope="module")
def engine():
    return import_or_skip_until("rocke_engine", BUILD_VARIANT)


@pytest.fixture(autouse=True)
def _unset_python_selector_knobs():
    with unset_knobs():
        yield


def _problem(**kw) -> UnifiedAttentionProblem:
    q = kw.get("max_seqlen_q", 1)
    base = {
        "total_q": q * kw.get("num_seqs", 1),
        "num_seqs": 1,
        "num_query_heads": 32,
        "num_kv_heads": 8,
        "head_size": 128,
        "block_size": 16,
        "max_seqlen_q": 1,
        "max_seqlen_k": max(q, 2048),
        "dtype": "bf16",
    }
    base.update(kw)
    return UnifiedAttentionProblem(**base)


_BIAS = {
    "none": {},
    "alibi": {"use_alibi": True},
    "qq": {"use_qq_bias": True},
    "softcap": {"softcap": 50.0},
    "additive": {"use_additive_bias": True},
}


_HEADS = ((64, 8), (32, 8), (16, 16), (32, 4), (8, 8))


def _grid(
    heads=_HEADS,
    seqlens=(1, 128, 512, 2048),
    biases=tuple(_BIAS),
    extras=({},),
):
    for (
        dtype,
        hs,
        bs,
        (nq, nkv),
        ns,
        q,
        sw,
        sinks,
        bias,
        fp8,
        extra,
    ) in itertools.product(
        ("bf16", "fp16"),
        (64, 128, 256),
        (16, 32, 64),
        heads,
        (1, 4),
        seqlens,
        (0, 256),
        (False, True),
        biases,
        (False, True),
        extras,
    ):
        yield _problem(
            dtype=dtype,
            head_size=hs,
            block_size=bs,
            num_query_heads=nq,
            num_kv_heads=nkv,
            num_seqs=ns,
            total_q=q * ns,
            max_seqlen_q=q,
            max_seqlen_k=max(q, 2048),
            sliding_window=sw,
            use_sinks=sinks,
            use_fp8=fp8,
            **_BIAS[bias],
            **extra,
        )


# ---------------------------------------------------------------------------
# Per-selector parity
# ---------------------------------------------------------------------------

_SELECTOR_ARCHES = ("gfx942", "gfx950", "gfx1250")


def _python_selectors(keys):
    """Map each binding key to ``au._<key>`` and whether it takes ``arch``."""
    out = {}
    for key in keys:
        fn = getattr(au, "_" + key)
        positional = [
            p
            for p in inspect.signature(fn).parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        ]
        out[key] = (fn, len(positional) >= 2)
    return out


def _check_selectors(engine, problems, knobs=None):
    """C++'s selectors with ``knobs`` set against Python's with every knob unset."""
    mapping = None
    bad = []
    for p in problems:
        d = asdict(p)
        for arch in _SELECTOR_ARCHES:
            with knob_set(knobs or {}):
                got = engine.unified_attention_tiled_2d_selectors(d, arch)
            if mapping is None:
                mapping = _python_selectors(got)
            for key, (fn, takes_arch) in mapping.items():
                want = fn(p, arch) if takes_arch else fn(p)
                if isinstance(want, tuple):
                    want = tuple(want)
                if got[key] != want:
                    bad.append(f"{arch} {key}: cpp={got[key]!r} py={want!r} {p}")
    assert not bad, f"{len(bad)} selector mismatches, first ones:\n" + "\n".join(
        bad[:10]
    )


def _selector_problems():
    yield from _grid(extras=({}, {"num_kv_blocks": 1 << 20}))
    # Problem fields the selectors read beyond shape and features: a
    # waves_per_eu pin, an explicit CTA target and CU count.
    yield from _grid(
        heads=((32, 8), (16, 16)),
        seqlens=(1, 512),
        biases=("none", "softcap"),
        extras=({"waves_per_eu": 2}, {"target_ctas": 16, "num_cus": 304}),
    )
    # Non-default masks: the bands the exp2_fast selector refuses.
    yield from _grid(
        heads=((32, 8), (64, 8)),
        seqlens=(1, 512, 2048),
        biases=("none",),
        extras=({"causal_top_left": True}, {"right_bound": 1}),
    )


def test_selector_keys_cover_every_public_selector(engine):
    got = engine.unified_attention_tiled_2d_selectors(asdict(_problem()), "gfx950")
    # Every key resolves to a Python selector, so nothing the hook adds is
    # silently uncompared.
    assert set(_python_selectors(got)) == set(got)


def test_selectors_match_python(engine):
    _check_selectors(engine, _selector_problems())


@pytest.mark.parametrize("knobs", KNOB_SETTINGS[1:], ids=knob_setting_id)
def test_selectors_ignore_python_knobs(engine, knobs):
    _check_selectors(
        engine,
        _grid(
            heads=((32, 8), (16, 16), (32, 4)),
            seqlens=(1, 512, 2048),
            biases=("none", "alibi", "additive"),
        ),
        knobs=knobs,
    )


# ---------------------------------------------------------------------------
# Spec parity
# ---------------------------------------------------------------------------

# Spec fields Python has and the C++ spec does not, each with the missing
# behaviour. Once a port adds the field to the binding's spec dict, the
# field-set test fails until the entry is removed here and the field compared.
_PY_ONLY_SPEC_FIELDS: dict[str, str] = {}

# gfx942 knobs carried by the C spec struct both arches share; the gfx950
# Python spec has no such fields.
_CPP_GFX942_ONLY_SPEC_FIELDS = frozenset(
    {
        "k_slice_hd",
        "kv_cache_policy",
        "ring_depth",
        "use_conflict_free_v",
        "use_conflict_free_v_ck_vlds",
        "use_conflict_free_v_store",
        "use_conflict_free_v_store_split",
        "use_global_load_lds_k",
        "use_causal_mask_phase_split",
        "use_iglp_opt",
        "use_k_hbm_direct",
        "use_k_sliced_ldsseq",
        "use_k_sliced_ring",
        "use_mfma_32x32x8",
        "use_q_direct_global",
        "use_q_major_grid",
        "use_qk_pv_sched_group_barrier",
        "use_v_hbm_direct",
    }
)


@dataclass(frozen=True)
class _Gap:
    behaviour: str
    fields: frozenset
    cohort: Callable[[UnifiedAttentionProblem, str], bool]


# Spec drift the C++ side still has to port. Remove a row (and its xfail
# below) when the port lands.
_KNOWN_SPEC_GAPS: dict[str, _Gap] = {}


def _norm(v):
    return list(v) if isinstance(v, tuple) else v


def _spec_pair(engine, p, arch):
    py = asdict(au._tiled_spec_from_problem(p, arch))
    cpp = engine.gfx950_attn_tiled_spec_from_problem(asdict(p), arch)
    return py, cpp


def _diff(py, cpp, fields):
    return sorted(k for k in fields if _norm(py[k]) != _norm(cpp[k]))


def _matrix_problems():
    """Hand-picked problems: the combo / single-batch combo / transposed cohorts
    and their boundaries, bias flags on each, fp8 and sinks."""

    def p(tq, ns, nq, nkv, hs, bs, q, k, **kw):
        return _problem(
            total_q=tq,
            num_seqs=ns,
            num_query_heads=nq,
            num_kv_heads=nkv,
            head_size=hs,
            block_size=bs,
            max_seqlen_q=q,
            max_seqlen_k=k,
            **kw,
        )

    return [
        # multi-batch decode / short-seqlen paths
        p(64, 64, 32, 32, 64, 32, 1, 4096),
        p(64, 64, 32, 32, 64, 32, 64, 4096),
        p(64, 64, 32, 32, 64, 32, 256, 4096),
        # combo_2d cohort (bf16 d64 b32 GQA-8 seqlen_q > 256), plain and biased
        p(512, 2, 64, 8, 64, 32, 512, 4096),
        p(1024, 4, 64, 8, 64, 32, 512, 4096),
        p(512, 2, 64, 8, 64, 32, 512, 4096, use_qq_bias=True),
        p(512, 2, 64, 8, 64, 32, 512, 4096, use_alibi=True),
        p(512, 2, 64, 8, 64, 32, 512, 4096, softcap=50.0),
        # combo_2d boundaries: seqlen_q, sliding window, dtype, head size, GQA
        p(512, 2, 64, 8, 64, 32, 256, 4096, use_qq_bias=True),
        p(512, 2, 64, 8, 64, 32, 200, 4096),
        p(512, 2, 64, 8, 64, 32, 512, 4096, sliding_window=512),
        p(512, 2, 64, 8, 64, 32, 512, 4096, dtype="fp16"),
        p(512, 2, 64, 8, 64, 32, 512, 4096, dtype="fp16", use_qq_bias=True),
        p(512, 2, 64, 8, 128, 32, 512, 4096),
        p(512, 2, 64, 8, 256, 32, 512, 4096),
        p(512, 2, 32, 4, 64, 32, 512, 4096),
        p(512, 2, 16, 4, 64, 32, 512, 4096),
        p(512, 2, 32, 32, 64, 32, 512, 4096),
        p(512, 2, 40, 8, 64, 32, 512, 4096),
        # single-batch combo cohort
        p(512, 1, 32, 32, 64, 32, 512, 4096),
        p(512, 1, 32, 32, 128, 32, 512, 4096),
        p(512, 1, 32, 32, 64, 32, 2048, 4096),
        p(512, 1, 32, 32, 128, 32, 2048, 4096),
        p(512, 1, 32, 32, 128, 64, 512, 4096),
        p(512, 1, 32, 32, 64, 32, 512, 4096, use_qq_bias=True),
        p(512, 1, 32, 32, 64, 32, 512, 4096, sliding_window=256),
        p(512, 1, 32, 32, 128, 16, 512, 4096, dtype="fp16", sliding_window=256),
        # single-batch d128 sliding-window combo at every block size, both dtypes
        p(8192, 1, 32, 8, 128, 16, 8192, 8192, sliding_window=4096),
        p(8192, 1, 32, 8, 128, 32, 8192, 8192, sliding_window=4096),
        p(8192, 1, 32, 8, 128, 64, 8192, 8192, sliding_window=4096),
        p(8192, 1, 32, 8, 128, 16, 8192, 8192, sliding_window=4096, dtype="fp16"),
        p(8192, 1, 32, 8, 128, 32, 8192, 8192, sliding_window=4096, dtype="fp16"),
        p(8192, 1, 32, 8, 128, 64, 8192, 8192, sliding_window=4096, dtype="fp16"),
        # fp8 single-batch combo and its sliding-window / sinks exclusions
        p(2048, 1, 64, 8, 128, 64, 2048, 2048, use_fp8=True),
        p(2048, 1, 64, 8, 64, 64, 2048, 2048, use_fp8=True),
        p(512, 1, 32, 32, 64, 32, 512, 4096, use_fp8=True),
        p(512, 1, 32, 32, 128, 16, 512, 4096, use_fp8=True, sliding_window=256),
        p(2048, 1, 64, 8, 128, 64, 2048, 2048, use_fp8=True, use_sinks=True),
        # head_size 192 single-batch combo, and its sinks exclusion
        p(2048, 1, 96, 96, 192, 16, 2048, 2048),
        p(512, 1, 96, 96, 192, 16, 512, 4096),
        p(2048, 1, 96, 96, 192, 16, 2048, 2048, use_sinks=True),
        # single-batch combo with a sliding window and/or sinks
        p(
            2048,
            1,
            128,
            8,
            128,
            64,
            2048,
            2048,
            dtype="fp16",
            use_sinks=True,
            sliding_window=128,
        ),
        p(2048, 1, 32, 8, 128, 32, 2048, 2048, sliding_window=4096),
        p(2048, 1, 32, 8, 128, 16, 2048, 2048, sliding_window=4096),
        p(512, 1, 128, 8, 128, 64, 512, 512, use_sinks=True),
        p(2048, 1, 128, 8, 128, 64, 2048, 2048, dtype="fp16", use_sinks=True),
        p(2048, 1, 64, 8, 64, 64, 2048, 2048, use_sinks=True, sliding_window=128),
        p(512, 1, 64, 8, 64, 64, 512, 512, dtype="fp16", sliding_window=256),
        # transposed 32x32 multi-batch path
        p(512, 4, 32, 32, 64, 32, 512, 4096),
        p(512, 4, 32, 32, 128, 32, 512, 4096),
        p(512, 4, 32, 32, 64, 16, 800, 4096),
        # fp8, sinks, the i64 KV exclusion
        p(512, 2, 32, 32, 64, 32, 512, 4096, use_fp8=True),
        p(512, 2, 32, 32, 64, 32, 512, 4096, use_fp8=True, sliding_window=256),
        p(64, 64, 32, 32, 64, 32, 1, 4096, use_sinks=True),
        p(512, 2, 64, 8, 64, 32, 512, 4096, use_sinks=True),
        p(512, 2, 64, 8, 64, 32, 512, 4096, num_kv_blocks=1 << 20),
        # D256 gfx950 fast path
        p(2048, 1, 32, 8, 256, 64, 2048, 2048),
        # mask band (gfx950 only), incl. the D256 fast path
        p(512, 2, 64, 8, 64, 32, 512, 4096, causal_top_left=True),
        p(512, 4, 32, 32, 128, 32, 512, 4096, right_bound=5),
        p(512, 1, 32, 32, 64, 32, 512, 4096, causal_top_left=True, right_bound=-1),
        p(2048, 1, 32, 8, 256, 64, 2048, 2048, right_bound=-1),
    ]


def _spec_problems():
    yield from _matrix_problems()
    # The binding rejects additive bias (not in the C++ spec), so no "additive".
    yield from _grid(biases=("none", "alibi", "qq", "softcap"))


def test_spec_field_sets(engine):
    py, cpp = _spec_pair(engine, _problem(), "gfx950")
    assert set(py) - set(cpp) == set(_PY_ONLY_SPEC_FIELDS)
    assert set(cpp) - set(py) == _CPP_GFX942_ONLY_SPEC_FIELDS


def _check_gfx950_spec(engine, problems, knobs=None):
    """C++'s gfx950 spec with ``knobs`` set against Python's with every knob
    unset; returns how many problems fell in each known gap's cohort."""
    arch = "gfx950"
    bad = []
    hits = dict.fromkeys(_KNOWN_SPEC_GAPS, 0)
    for p in problems:
        py = asdict(au._tiled_spec_from_problem(p, arch))
        with knob_set(knobs or {}):
            cpp = engine.gfx950_attn_tiled_spec_from_problem(asdict(p), arch)
        skip = set()
        for name, gap in _KNOWN_SPEC_GAPS.items():
            if gap.cohort(p, arch):
                hits[name] += 1
                skip |= gap.fields
        diff = _diff(py, cpp, (set(py) & set(cpp)) - skip)
        if diff:
            bad.append(f"{diff}: {p}")
    assert not bad, f"{len(bad)} spec mismatches, first ones:\n" + "\n".join(bad[:10])
    return hits


def test_gfx950_spec_matches_python(engine):
    hits = _check_gfx950_spec(engine, _spec_problems())
    # Each gap's cohort must be exercised, or its xfail below passes vacuously.
    assert all(hits.values()), hits


@pytest.mark.parametrize("knobs", KNOB_SETTINGS[1:], ids=knob_setting_id)
def test_gfx950_spec_ignores_python_knobs(engine, knobs):
    problems = itertools.chain(
        _matrix_problems(),
        _grid(heads=((32, 8), (16, 16)), seqlens=(1, 512), biases=("none", "alibi")),
    )
    _check_gfx950_spec(engine, problems, knobs=knobs)


# Generated only while a gap is listed: an empty parameter set would report a
# skip that names no lane.
if _KNOWN_SPEC_GAPS:

    @pytest.mark.parametrize(
        "gap",
        [
            pytest.param(
                name,
                marks=pytest.mark.xfail(
                    strict=True, raises=AssertionError, reason=gap.behaviour
                ),
            )
            for name, gap in _KNOWN_SPEC_GAPS.items()
        ],
    )
    def test_known_cpp_spec_gap(engine, gap):
        arch = "gfx950"
        g = _KNOWN_SPEC_GAPS[gap]
        bad = []
        for p in _spec_problems():
            if not g.cohort(p, arch):
                continue
            py, cpp = _spec_pair(engine, p, arch)
            diff = _diff(py, cpp, g.fields & set(py) & set(cpp))
            if diff:
                bad.append(f"{diff}: {p}")
        assert not bad, f"{len(bad)} problems still drift, first ones:\n" + "\n".join(
            bad[:5]
        )


def _outcome(fn, *args):
    try:
        return fn(*args), None
    except (ValueError, RuntimeError, NotImplementedError) as e:
        return None, type(e)


def test_gfx942_spec_matches_python(engine):
    arch = "gfx942"
    bad = []
    for p in _matrix_problems():
        if au._gfx942_4warp_fast(p, arch):
            continue  # routed to the 4-warp GQA builder, which has its own spec
        py, py_err = _outcome(au._tiled_spec_from_problem, p, arch)
        cpp, cpp_err = _outcome(
            engine.gfx942_attn_tiled_spec_from_problem, asdict(p), arch
        )
        if py_err or cpp_err:
            if py_err != cpp_err:
                bad.append(f"raises {py_err} in Python, {cpp_err} in C++: {p}")
            continue
        py = asdict(py)
        diff = _diff(py, cpp, set(py) & set(cpp))
        if diff:
            bad.append(f"{diff}: {p}")
    assert not bad, f"{len(bad)} spec mismatches, first ones:\n" + "\n".join(bad[:10])


def _gfx942_exp2_fast_problems():
    """Production-shaped gfx942 problems over the bodies ``use_exp2_fast`` decides on:
    every head size, block size, group size, length, batch, window and sinks cell the
    adopted bodies sit in, plus the cells beside them (another group size, block size
    or feature), with and without softcap."""
    for (
        dtype,
        hs,
        bs,
        (nq, nkv),
        ns,
        q,
        sw,
        sinks,
        bias,
    ) in itertools.product(
        ("bf16", "fp16"),
        (64, 128, 256),
        (16, 32, 64),
        (
            (64, 8),
            (32, 8),
            (32, 4),
            (16, 2),
            (32, 32),
            (40, 40),
            (128, 8),
            (28, 4),
            (8, 1),
        ),
        (1, 4, 16),
        (1, 256, 512, 768, 1024, 4096),
        (0, 128),
        (False, True),
        ("none", "softcap"),
    ):
        yield _problem(
            dtype=dtype,
            head_size=hs,
            block_size=bs,
            num_query_heads=nq,
            num_kv_heads=nkv,
            num_seqs=ns,
            total_q=q * ns,
            max_seqlen_q=q,
            max_seqlen_k=max(q, 512),
            sliding_window=sw,
            use_sinks=sinks,
            num_cus=304,
            num_kv_blocks=ns * -(-max(q, 512) // bs) + 8,
            **_BIAS[bias],
        )


def test_gfx942_exp2_fast_selector_matches_python(engine):
    """The native gfx942 body table takes the same decision as Python's on every
    cell of the grid, and the grid reaches every (body, group size) the table lists
    (three group sizes of a body listed for every group size) and both outcomes.

    A cell the grid never reaches would leave a hand-copied row of the C table
    unchecked, so a row that drifted there could not fail this test."""
    arch = "gfx942"
    bad = []
    reached = {}
    decisions = set()
    for p in _gfx942_exp2_fast_problems():
        got = engine.unified_attention_tiled_2d_selectors(asdict(p), arch)
        want = au._enable_2d_exp2_fast(p, arch)
        decisions.add(want)
        if got["enable_2d_exp2_fast"] != want:
            bad.append(f"cpp={got['enable_2d_exp2_fast']!r} py={want!r} {p}")
        if want:
            reached.setdefault(au._gfx942_2d_body(p, arch), set()).add(
                p.num_queries_per_kv
            )
    assert not bad, f"{len(bad)} selector mismatches, first ones:\n" + "\n".join(
        bad[:10]
    )
    assert decisions == {False, True}
    assert set(reached) == set(au._GFX942_2D_EXP2_FAST_BODIES)
    unreached = []
    for body, groups in au._GFX942_2D_EXP2_FAST_BODIES.items():
        if groups is None:
            if len(reached[body]) < 3:
                unreached.append(f"{body}: every group size, reached {reached[body]}")
        elif not set(groups) <= reached[body]:
            unreached.append(f"{body}: lists {groups}, reached {reached[body]}")
    assert not unreached, "the grid misses table cells:\n" + "\n".join(unreached)


@pytest.mark.parametrize("pin", (None, 1, 2, 3, 4))
def test_gfx942_exp2_fast_wpe_pin_matches_python(engine, pin):
    """A waves-per-EU pin other than the measured value keeps the knob off in both
    engines (the selector and the built spec); a pin equal to it changes nothing."""
    arch = "gfx942"
    seen_on = 0
    for dtype, hs, bs, heads, q, sinks in (
        ("bf16", 128, 64, (32, 8), 512, False),
        ("fp16", 128, 64, (32, 8), 512, False),
        ("fp16", 64, 16, (32, 4), 1024, False),
        ("bf16", 64, 16, (64, 8), 1024, True),
    ):
        p = _problem(
            dtype=dtype,
            head_size=hs,
            block_size=bs,
            num_query_heads=heads[0],
            num_kv_heads=heads[1],
            num_seqs=1,
            total_q=q,
            max_seqlen_q=q,
            max_seqlen_k=q,
            use_sinks=sinks,
            num_cus=304,
            num_kv_blocks=q // bs + 8,
            waves_per_eu=pin,
        )
        want = au._enable_2d_exp2_fast(p, arch)
        got = engine.unified_attention_tiled_2d_selectors(asdict(p), arch)
        assert got["enable_2d_exp2_fast"] == want, p
        assert want == (pin in (None, 2)), p
        spec = engine.gfx942_attn_tiled_spec_from_problem(asdict(p), arch)
        assert spec["use_exp2_fast"] == want, p
        seen_on += want
    assert seen_on == (4 if pin in (None, 2) else 0)


@pytest.mark.parametrize("backend", (None, "llvm", "hipcc"))
def test_gfx942_exp2_fast_compile_backend_matches_python(engine, backend):
    """An explicit hipcc backend pin keeps the knob off in both engines' selectors;
    llvm and no pin change nothing."""
    arch = "gfx942"
    seen_on = 0
    for dtype, hs, bs, heads, q, sinks in (
        ("bf16", 128, 64, (32, 8), 512, False),
        ("fp16", 128, 64, (32, 8), 512, False),
        ("fp16", 64, 16, (32, 4), 1024, False),
        ("bf16", 64, 16, (64, 8), 1024, True),
    ):
        p = _problem(
            dtype=dtype,
            head_size=hs,
            block_size=bs,
            num_query_heads=heads[0],
            num_kv_heads=heads[1],
            num_seqs=1,
            total_q=q,
            max_seqlen_q=q,
            max_seqlen_k=q,
            use_sinks=sinks,
            num_cus=304,
            num_kv_blocks=q // bs + 8,
            compile_backend=backend,
        )
        want = au._enable_2d_exp2_fast(p, arch)
        got = engine.unified_attention_tiled_2d_selectors(asdict(p), arch)
        assert got["enable_2d_exp2_fast"] == want, p
        assert want == (backend != "hipcc"), p
        seen_on += want
    assert seen_on == (0 if backend == "hipcc" else 4)


def test_gfx942_spec_matches_python_on_exp2_fast_bodies(engine):
    arch = "gfx942"
    bad = []
    knob_on = 0
    for p in _gfx942_exp2_fast_problems():
        if au._gfx942_4warp_fast(p, arch) or p.select_path(arch) != "2d":
            continue  # the 4-wave GQA builder has its own spec; 3D is another spec
        py, py_err = _outcome(au._tiled_spec_from_problem, p, arch)
        cpp, cpp_err = _outcome(
            engine.gfx942_attn_tiled_spec_from_problem, asdict(p), arch
        )
        if py_err or cpp_err:
            if py_err != cpp_err:
                bad.append(f"raises {py_err} in Python, {cpp_err} in C++: {p}")
            continue
        py = asdict(py)
        knob_on += py["use_exp2_fast"]
        diff = _diff(py, cpp, set(py) & set(cpp))
        if diff:
            bad.append(f"{diff}: {p}")
    assert not bad, f"{len(bad)} spec mismatches, first ones:\n" + "\n".join(bad[:10])
    assert knob_on, "no cell resolved the knob on"


def _boundary_tile_mask_problems():
    """Production-shaped problems over the bodies ``use_boundary_tile_mask`` decides on:
    every head size, block size, group size, batch, window width and sinks cell the
    adopted bodies sit in, plus the cells beside them (another group size, block size,
    window width or feature), with and without softcap."""
    for (
        dtype,
        hs,
        bs,
        (nq, nkv),
        ns,
        q,
        sw,
        sinks,
        bias,
    ) in itertools.product(
        ("bf16", "fp16"),
        (64, 128, 256),
        (16, 32, 64),
        (
            (64, 8),
            (32, 8),
            (32, 4),
            (16, 2),
            (16, 16),
            (32, 32),
            (40, 40),
            (8, 1),
        ),
        (1, 4),
        (1024, 4096),
        (0, 128, 256, 257, 384, 511, 512, 1024),
        (False, True),
        ("none", "softcap"),
    ):
        yield _problem(
            dtype=dtype,
            head_size=hs,
            block_size=bs,
            num_query_heads=nq,
            num_kv_heads=nkv,
            num_seqs=ns,
            total_q=q * ns,
            max_seqlen_q=q,
            max_seqlen_k=q,
            sliding_window=sw,
            use_sinks=sinks,
            num_cus=304,
            num_kv_blocks=ns * -(-q // bs) + 8,
            **_BIAS[bias],
        )


@pytest.mark.parametrize("arch", ("gfx942", "gfx950"))
def test_boundary_tile_mask_selector_matches_python(engine, arch):
    """The native selector takes the same decision as Python's on every cell of the
    grid; the grid reaches every adopted body and both outcomes on gfx942, and gfx950
    resolves off everywhere in both engines."""
    bad = []
    reached = set()
    decisions = set()
    for p in _boundary_tile_mask_problems():
        got = engine.unified_attention_tiled_2d_selectors(asdict(p), arch)
        want = au._enable_2d_boundary_tile_mask(p, arch)
        decisions.add(want)
        if got["enable_2d_boundary_tile_mask"] != want:
            bad.append(f"cpp={got['enable_2d_boundary_tile_mask']!r} py={want!r} {p}")
        if want and arch == "gfx942":
            reached.add(au._gfx942_2d_body(p, arch))
    assert not bad, f"{len(bad)} selector mismatches, first ones:\n" + "\n".join(
        bad[:10]
    )
    if arch == "gfx942":
        assert decisions == {False, True}
        assert reached == set(au._GFX942_2D_BOUNDARY_TILE_MASK_BODIES)
    else:
        assert decisions == {False}


@pytest.mark.parametrize("pin", (None, 1, 2, 3, 4))
def test_boundary_tile_mask_wpe_pin_matches_python(engine, pin):
    """A waves-per-EU pin other than the measured value keeps the knob off in both
    engines (the selector and the built spec); a pin equal to it changes nothing."""
    arch = "gfx942"
    seen_on = 0
    for dtype, hs, bs, heads, q, sw in (
        ("bf16", 64, 16, (32, 4), 1024, 0),
        ("fp16", 64, 32, (64, 8), 1024, 0),
        ("fp16", 128, 16, (32, 8), 1024, 0),
        ("fp16", 256, 16, (16, 16), 4096, 1024),
    ):
        p = _problem(
            dtype=dtype,
            head_size=hs,
            block_size=bs,
            num_query_heads=heads[0],
            num_kv_heads=heads[1],
            num_seqs=4 if hs == 128 else 1,
            total_q=q * (4 if hs == 128 else 1),
            max_seqlen_q=q,
            max_seqlen_k=q,
            sliding_window=sw,
            num_cus=304,
            num_kv_blocks=(4 if hs == 128 else 1) * q // bs + 8,
            waves_per_eu=pin,
        )
        want = au._enable_2d_boundary_tile_mask(p, arch)
        got = engine.unified_attention_tiled_2d_selectors(asdict(p), arch)
        assert got["enable_2d_boundary_tile_mask"] == want, p
        assert want == (pin in (None, 2)), p
        spec = engine.gfx942_attn_tiled_spec_from_problem(asdict(p), arch)
        assert spec["use_boundary_tile_mask"] == want, p
        seen_on += want
    assert seen_on == (4 if pin in (None, 2) else 0)


# One problem per adopted body of each knob (single sequence, no window unless the body
# is windowed), for the clauses the big grids hold fixed.
_ADOPTED_FOR_CLAUSES = (
    # (knob, dtype, head size, block size, heads, q, window, batch)
    ("exp2_fast", "bf16", 128, 64, (32, 8), 512, 0, 1),
    ("exp2_fast", "fp16", 64, 16, (32, 4), 1024, 0, 1),
    ("boundary_tile_mask", "bf16", 64, 16, (32, 4), 1024, 0, 1),
    ("boundary_tile_mask", "fp16", 64, 32, (64, 8), 1024, 0, 1),
    ("boundary_tile_mask", "fp16", 128, 16, (32, 8), 1024, 0, 4),
    ("boundary_tile_mask", "fp16", 256, 16, (16, 16), 4096, 1024, 1),
)


def _adopted_problem(row, **kw):
    knob, dtype, hs, bs, heads, q, sw, ns = row
    return knob, _problem(
        dtype=dtype,
        head_size=hs,
        block_size=bs,
        num_query_heads=heads[0],
        num_kv_heads=heads[1],
        num_seqs=ns,
        total_q=q * ns,
        max_seqlen_q=q,
        max_seqlen_k=q,
        sliding_window=sw,
        num_cus=304,
        num_kv_blocks=ns * -(-q // bs) + 8,
        **kw,
    )


def _python_and_native(engine, knob, p, arch="gfx942"):
    want = getattr(au, f"_enable_2d_{knob}")(p, arch)
    got = engine.unified_attention_tiled_2d_selectors(asdict(p), arch)[
        f"enable_2d_{knob}"
    ]
    return want, got


@pytest.mark.parametrize("row", _ADOPTED_FOR_CLAUSES, ids=lambda r: f"{r[0]}-{r[2]}")
@pytest.mark.parametrize("backend", (None, "llvm", "hipcc"))
def test_adopted_bodies_follow_the_compile_backend_in_both_engines(
    engine, row, backend
):
    """An explicit hipcc pin turns either knob off in both engines' selectors; llvm and
    no pin leave the adopted body on."""
    knob, p = _adopted_problem(row, compile_backend=backend)
    want, got = _python_and_native(engine, knob, p)
    assert got == want, p
    assert want == (backend != "hipcc"), p


@pytest.mark.parametrize("row", _ADOPTED_FOR_CLAUSES, ids=lambda r: f"{r[0]}-{r[2]}")
@pytest.mark.parametrize("emit_lse", (False, True))
def test_adopted_bodies_follow_emit_lse_in_both_engines(engine, row, emit_lse):
    """An LSE output turns either knob off in both engines' selectors."""
    knob, p = _adopted_problem(row, emit_lse=emit_lse)
    want, got = _python_and_native(engine, knob, p)
    assert got == want, p
    assert want == (not emit_lse), p


@pytest.mark.parametrize("row", _ADOPTED_FOR_CLAUSES, ids=lambda r: f"{r[0]}-{r[2]}")
def test_pure_decode_batches_follow_the_knob_rules_in_both_engines(engine, row):
    """A one-token batch of an adopted body: the boundary-tile-mask knob is off in both
    engines (the A/B measured prefill only); exp2_fast is unaffected by decode."""
    knob, p = _adopted_problem(row)
    decode = replace(p, max_seqlen_q=1, total_q=p.num_seqs)
    want, got = _python_and_native(engine, knob, decode)
    assert got == want, decode
    if knob == "boundary_tile_mask":
        assert want is False, decode


def test_gfx942_spec_matches_python_on_boundary_tile_mask_bodies(engine):
    """The native spec builder sets the knob exactly as Python's does, and every other
    spec field agrees, on every grid cell that resolves a 2D spec."""
    arch = "gfx942"
    bad = []
    knob_on = 0
    for p in _boundary_tile_mask_problems():
        if au._gfx942_4warp_fast(p, arch) or p.select_path(arch) != "2d":
            continue  # the 4-wave GQA builder has its own spec; 3D is another spec
        py, py_err = _outcome(au._tiled_spec_from_problem, p, arch)
        cpp, cpp_err = _outcome(
            engine.gfx942_attn_tiled_spec_from_problem, asdict(p), arch
        )
        if py_err or cpp_err:
            if py_err != cpp_err:
                bad.append(f"raises {py_err} in Python, {cpp_err} in C++: {p}")
            continue
        py = asdict(py)
        knob_on += py["use_boundary_tile_mask"]
        diff = _diff(py, cpp, set(py) & set(cpp))
        if diff:
            bad.append(f"{diff}: {p}")
    assert not bad, f"{len(bad)} spec mismatches, first ones:\n" + "\n".join(bad[:10])
    assert knob_on, "no cell resolved the knob on"


# Python tiled-3D spec fields the C++ 3D spec has no slot for, per arch.
_PY_ONLY_3D_SPEC_FIELDS: dict[str, dict[str, str]] = {"gfx942": {}, "gfx950": {}}


# The C 3D spec struct both arches share carries the gfx950 mask band and additive
# bias.
_CPP_ONLY_3D_SPEC_FIELDS = {
    "gfx942": {"causal_top_left", "right_bound", "emit_lse", "use_additive_bias"},
    "gfx950": set(),
}


@pytest.mark.parametrize("arch", ("gfx942", "gfx950"))
def test_tiled_3d_spec_matches_python(engine, arch):
    bad = []
    for p in _matrix_problems():
        p = replace(p, max_seqlen_q=1, total_q=p.num_seqs)
        hook = getattr(engine, f"{arch}_attn_tiled_3d_spec_from_problem")
        if arch == "gfx942" and not p.default_mask:
            # Python's gfx942 spec class has no band fields (TypeError); the
            # C++ gfx942 validator rejects the band instead.
            with pytest.raises(TypeError):
                au._tiled_3d_spec_from_problem(p, arch)
            with pytest.raises(ValueError, match="gfx942 tiled attention does not"):
                hook(asdict(p), arch)
            continue
        py, py_err = _outcome(au._tiled_3d_spec_from_problem, p, arch)
        cpp, cpp_err = _outcome(hook, asdict(p), arch)
        if py_err or cpp_err:
            if py_err != cpp_err:
                bad.append(f"raises {py_err} in Python, {cpp_err} in C++: {p}")
            continue
        py = asdict(py)
        assert set(py) - set(cpp) == set(_PY_ONLY_3D_SPEC_FIELDS[arch])
        assert set(cpp) - set(py) == _CPP_ONLY_3D_SPEC_FIELDS[arch]
        diff = _diff(py, cpp, set(py) & set(cpp))
        if diff:
            bad.append(f"{diff}: {p}")
    assert not bad, "\n".join(bad[:10])
