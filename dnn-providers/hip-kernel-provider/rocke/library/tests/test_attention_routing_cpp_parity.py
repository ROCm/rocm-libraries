# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""The C++ unified-attention routing and coverage gates agree with Python.

Routing (``select_path`` / ``select_2d`` / ``select_3d``) must match exactly.
The gates must reject with Python's reason wherever Python rejects. Where Python
admits a problem the C++ builders cannot build yet, the C++ gate rejects it with
a "not ported to C++" reason instead; each such reason is checked against the
condition that is meant to trigger it. For the tiled 2D gate the test derives
the exact expected answer from the Python predicates, and checks that every
problem C++ admits actually builds."""

from __future__ import annotations

import itertools
from dataclasses import asdict, replace

import pytest
from kernels.common.attention_unified import (
    UnifiedAttentionProblem,
    _canonical_arch_for_selection,
    _gfx942_4warp_fast,
    _reject_fp8_format_arch_mismatch,
    _reject_dropout,
    _reject_lse,
    _reject_mask_on_arch,
    _reject_mask_semantics,
    supports_native_unified_attention,
    supports_native_unified_attention_3d_tiled,
    supports_native_unified_attention_tiled,
)
from rocke.tests.lanes import BUILD_VARIANT, import_or_skip_until

from ._python_selector_knobs import (
    KNOB_SETTINGS,
    knob_set,
    knob_setting_id,
    unset_knobs,
)

_ARCHES = (
    "gfx942",
    "gfx950",
    "gfx942:sramecc+",
    "GFX950",
    "gfx1250",
    "gfx90a",
    "gfx1100",
)

# (num_query_heads, num_kv_heads): MHA, nqpk 4 / 3 / 16 / 20.
_HEADS = ((8, 8), (32, 8), (24, 8), (32, 2), (40, 2))


@pytest.fixture(scope="module")
def engine():
    return import_or_skip_until("rocke_engine", BUILD_VARIANT)


@pytest.fixture(autouse=True)
def _unset_python_selector_knobs():
    with unset_knobs():
        yield


def _problem(**kw) -> UnifiedAttentionProblem:
    base = {
        "total_q": 4,
        "num_seqs": 4,
        "num_query_heads": 32,
        "num_kv_heads": 8,
        "head_size": 128,
        "block_size": 16,
        "max_seqlen_q": 1,
        "max_seqlen_k": 8192,
        "dtype": "bf16",
    }
    base.update(kw)
    return UnifiedAttentionProblem(**base)


def _routing_problems():
    for (
        head_size,
        block_size,
        sliding_window,
        max_seqlen_q,
        max_seqlen_k,
        num_seqs,
        (nq, nkv),
        (num_cus, target_ctas),
        dtype,
    ) in itertools.product(
        (64, 128, 256),
        (16, 32, 64),
        (0, 128),
        (1, 7, 256, 1024),
        (1, 512, 513, 8192),
        (1, 4, 64),
        _HEADS,
        ((80, 0), (304, 0), (304, 16), (120, 100000)),
        ("bf16", "fp8"),
    ):
        yield _problem(
            total_q=num_seqs * max_seqlen_q,
            num_seqs=num_seqs,
            num_query_heads=nq,
            num_kv_heads=nkv,
            head_size=head_size,
            block_size=block_size,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            sliding_window=sliding_window,
            num_cus=num_cus,
            target_ctas=target_ctas,
            dtype=dtype,
        )


def test_routing_matches_python(engine):
    for p in _routing_problems():
        d = asdict(p)
        assert engine.unified_attention_select_path(d) == p.select_path(), p
        assert engine.unified_attention_select_2d(d) == asdict(p.select_2d()), p
        attn, reduce = p.select_3d()
        assert engine.unified_attention_select_3d(d) == (
            asdict(attn),
            asdict(reduce),
        ), p


def test_routing_rejects_bad_head_ratio(engine):
    d = asdict(_problem(num_query_heads=30, num_kv_heads=8))
    for fn in (
        engine.unified_attention_select_path,
        engine.unified_attention_select_2d,
        engine.unified_attention_select_3d,
    ):
        with pytest.raises(ValueError):
            fn(d)


def _flag_variants(p: UnifiedAttentionProblem):
    for (
        (use_fp8, fp8_fnuz),
        q_dtype,
        bias,
        (top_left, right_bound),
    ) in itertools.product(
        ((False, False), (True, False), (True, True), (False, True)),
        (None, "fp16", "fp8"),
        (None, "use_alibi", "use_qq_bias", "use_additive_bias"),
        itertools.product((False, True), (-1, 0, 5)),
    ):
        kw = {
            "use_fp8": use_fp8,
            "fp8_fnuz": fp8_fnuz,
            "q_dtype": q_dtype,
            "causal_top_left": top_left,
            "right_bound": right_bound,
        }
        if bias is not None:
            kw[bias] = True
        yield replace(p, **kw)


def _shape_variants():
    for dtype, head_size, block_size, (nq, nkv) in itertools.product(
        ("fp16", "bf16", "fp32"),
        (64, 96, 128, 256),
        (8, 16, 64),
        ((8, 8), (24, 8), (32, 2), (40, 2), (30, 8)),
    ):
        yield _problem(
            dtype=dtype,
            head_size=head_size,
            block_size=block_size,
            num_query_heads=nq,
            num_kv_heads=nkv,
        )


def _lse_variants():
    for base, kw in itertools.product(
        (_problem(), _problem(head_size=96), _problem(dtype="fp16", head_size=64)),
        ({}, {"use_sinks": True}, {"right_bound": -1}, {"use_fp8": True}),
    ):
        yield replace(base, emit_lse=True, **kw)


def _dropout_variants():
    for base, kw in itertools.product(
        (_problem(), _problem(max_seqlen_q=64, head_size=64, dtype="fp16")),
        (
            {"dropout": True},
            {"dropout_mask": True},
            {"dropout": True, "use_fp8": True},
            {"dropout_mask": True, "use_fp8": True},
            {"dropout": True, "emit_lse": True},
            {"dropout": True, "use_sinks": True},
            {"dropout_mask": True, "right_bound": -1},
        ),
    ):
        yield replace(base, **kw)


def _gate_problems():
    yield from _shape_variants()
    for base in (_problem(), _problem(head_size=96)):
        yield from _flag_variants(base)
    yield from _lse_variants()
    yield from _dropout_variants()


def _python_gate(fn, p, arch):
    try:
        return fn(p, arch)
    except ValueError as e:
        return False, str(e)


def _check_tiled_3d(engine, cases, knobs=None):
    """C++'s 3D gate with ``knobs`` set against Python's with every knob unset."""
    for p, arch in cases:
        with knob_set(knobs or {}):
            ok, reason = engine.unified_attention_supports_tiled_3d(asdict(p), arch)
        py_ok, py_reason = _python_gate(
            supports_native_unified_attention_3d_tiled, p, arch
        )
        canon = _canonical_arch_for_selection(arch)
        ctx = (p, arch, py_ok, py_reason)
        if reason == "gfx1250 tiled 3D is not ported to C++":
            assert not ok and canon == "gfx1250", ctx
        else:
            assert (ok, reason) == (py_ok, py_reason), ctx


def test_tiled_3d_gate_matches_python(engine):
    # _tiled_2d_shapes() adds the caches that need i64 KV addressing.
    _check_tiled_3d(
        engine,
        itertools.chain(
            itertools.product(_gate_problems(), _ARCHES),
            itertools.product(_tiled_2d_shapes(), ("gfx942", "gfx950")),
        ),
    )


def _knob_gate_shapes():
    """Every third tiled shape: the stride is prime to the extras axis, so every
    extra (the i64 and 2 GiB caches included) is sampled, at a third of the cost
    the knob settings multiply."""
    return itertools.islice(_tiled_2d_shapes(), 0, None, 3)


@pytest.mark.parametrize("knobs", KNOB_SETTINGS[1:], ids=knob_setting_id)
def test_tiled_3d_gate_ignores_python_knobs(engine, knobs):
    _check_tiled_3d(
        engine, itertools.product(_knob_gate_shapes(), ("gfx942", "gfx950")), knobs
    )


def test_tiled_3d_admitted_problems_build(engine):
    """Every problem the C++ 3D gate admits lowers through the C++ 3D segment
    builder, from the spec the C++ 3D selectors build."""
    seen = set()
    for p, arch in itertools.product(_tiled_2d_shapes(), ("gfx942", "gfx950")):
        ok, _ = engine.unified_attention_supports_tiled_3d(asdict(p), arch)
        if not ok:
            continue
        spec = getattr(engine, f"{arch}_attn_tiled_3d_spec_from_problem")(
            asdict(p), arch
        )
        key = (arch, repr(sorted(spec.items())))
        if key in seen:
            continue
        seen.add(key)
        lower = getattr(engine, f"{arch}_attention_tiled_3d_lower_llvm")
        assert lower(spec, arch), (p, arch, spec)


def test_scalar_gate_matches_python(engine):
    for p, arch in itertools.product(_gate_problems(), _ARCHES):
        ok, reason = engine.unified_attention_supports_scalar(asdict(p), arch)
        py_ok, py_reason = _python_gate(supports_native_unified_attention, p, arch)
        assert (ok, reason) == (py_ok, py_reason), (p, arch)


# The arch spellings a HIP device query actually hands a caller, plus the two
# that resolve to nothing. ``_ARCHES`` carries one decorated and one upper-case
# name, but the gates canonicalise before the fp8 encoding check runs, so those
# rows never reached that check with a raw string. These do.
_FP8_ARCH_SPELLINGS = (
    "gfx942",
    "GFX942",
    " gfx942 ",
    "gfx942:sramecc+:xnack-",
    "gfx942:sramecc+",
    "gfx950",
    "GFX950",
    "gfx950:sramecc+:xnack-",
    "   ",  # resolves to the empty name, which is refused rather than guessed
    "nonsense",
    "NONSENSE",
)


@pytest.mark.parametrize("arch", ("", "   ", None, "nonsense"))
def test_fp8_encoding_gate_returns_a_verdict_for_an_unresolvable_arch(arch):
    """An arch the registry cannot resolve gets ``(False, reason)``, not a raise.

    This is a ``(bool, str)`` API, and every caller treats it as total: an
    escaping exception does not become a refusal, it becomes a traceback out of
    a selection path that was asking a yes-or-no question. ``arch_fp8_is_fnuz``
    raises ``ValueError`` for a blank name and ``KeyError`` for an unknown one,
    so both have to be caught, and a blank arch is the one a caller reaches by
    simply not setting the field.

    Checked without the C++ engine, unlike the parity test below: the claim is
    about the Python gate's totality, which holds whether or not the engine is
    built.
    """
    from types import SimpleNamespace

    problem = SimpleNamespace(use_fp8=True, fp8_fnuz=True)
    verdict = _reject_fp8_format_arch_mismatch(problem, arch)
    assert isinstance(verdict, tuple) and len(verdict) == 2, verdict
    ok, reason = verdict
    assert ok is False
    assert isinstance(reason, str) and reason, reason


@pytest.mark.parametrize("arch", _FP8_ARCH_SPELLINGS)
@pytest.mark.parametrize("fp8_fnuz", (False, True))
def test_fp8_encoding_gate_matches_python_on_device_arch_spellings(
    engine, arch, fp8_fnuz
):
    """The fp8 encoding gate must agree on the arch strings a device reports.

    Python normalises (``arch.strip().lower()`` then
    ``base_arch_from_target_id``) before the encoding lookup. The C++ twin fed
    the raw string to ``rocke_arch_target_from_gfx``, a plain strcmp over the
    registry, so ``GFX942`` and ``gfx942:sramecc+:xnack-`` -- what
    ``hipGetDeviceProperties`` returns -- were refused as unknown targets by one
    engine and served by the other. Nothing caught it: every arch in
    ``_ARCHES`` reaches the other gates through
    ``_canonical_arch_for_selection`` first, which had already normalised the
    string by the time the fp8 check ran.

    The unresolvable spellings are in the list too, because the reasons differ
    (a blank arch is refused on its own terms, an unknown one quotes the
    NORMALISED name back) and both texts are compared exactly.

    ``""`` is deliberately NOT here: ``_canonical_arch_for_selection`` resolves
    an empty arch to the RUNNING DEVICE by design (the launch path), so Python's
    answer depends on the host while the C++ binding refuses it outright. That
    is a pre-existing, documented split and not this gate's.
    """
    problem = _problem(use_fp8=True, fp8_fnuz=fp8_fnuz)
    got = _python_gate(
        lambda p, a: engine.unified_attention_supports_scalar(asdict(p), a),
        problem,
        arch,
    )
    want = _python_gate(supports_native_unified_attention, problem, arch)
    assert got == want, (arch, fp8_fnuz)


def _expected_tiled_2d(p: UnifiedAttentionProblem, arch: str):
    """The exact (ok, reason) the C++ 2D gate must return."""
    canon = _canonical_arch_for_selection(arch)
    if canon == "gfx1250":
        # C++ has no gfx1250 tiled 2D: only the shared rejects run first.
        rejected = (
            _reject_lse(p, canon, "tiled 2D")
            or _reject_dropout(p, canon, "tiled 2D")
            or _reject_mask_semantics(p)
            or _reject_mask_on_arch(p, canon)
            or _reject_fp8_format_arch_mismatch(p, canon)
        )
        if rejected is not None:
            return rejected
        if p.softcap > 0:
            return False, "gfx1250 tiled 2D does not support softcap yet"
        if p.use_additive_bias:
            return False, "additive bias is only implemented on gfx950"
        return False, "gfx1250 tiled 2D is not ported to C++"
    return _python_gate(supports_native_unified_attention_tiled, p, arch)


def _tiled_2d_shapes():
    for (
        dtype,
        head_size,
        block_size,
        (nq, nkv),
        num_seqs,
        max_seqlen_q,
        sliding_window,
        extra,
    ) in itertools.product(
        ("fp16", "bf16"),
        (64, 128, 256),
        (16, 32, 64),
        ((8, 8), (32, 8), (64, 8), (40, 2)),
        (1, 4),
        (1, 512, 1024, 2048),
        (0, 256),
        (
            None,
            "use_sinks",
            "softcap",
            "use_alibi",
            "use_qq_bias",
            "num_kv_blocks",
            "kv_2gib",
        ),
    ):
        kw = {}
        if extra == "softcap":
            kw["softcap"] = 30.0
        elif extra == "num_kv_blocks":
            kw["num_kv_blocks"] = 1 << 22  # past the i32 KV buffer range
        elif extra == "kv_2gib":
            # Past the 0x7FFF0000-byte buffer bound but within 2^31 bytes, which
            # only the gfx942 3D wide and fp8 K/V loaders read with i32 offsets.
            kw["num_kv_blocks"] = (1 << 31) // (block_size * nkv * head_size * 2)
        elif extra is not None:
            kw[extra] = True
        yield _problem(
            dtype=dtype,
            head_size=head_size,
            block_size=block_size,
            num_query_heads=nq,
            num_kv_heads=nkv,
            num_seqs=num_seqs,
            total_q=num_seqs * max_seqlen_q,
            max_seqlen_q=max_seqlen_q,
            sliding_window=sliding_window,
            **kw,
        )


def _check_tiled_2d(engine, problems, arches, knobs=None):
    """C++'s 2D gate with ``knobs`` set against Python's with every knob unset."""
    for p, arch in itertools.product(problems, arches):
        with knob_set(knobs or {}):
            got = tuple(engine.unified_attention_supports_tiled_2d(asdict(p), arch))
        assert got == _expected_tiled_2d(p, arch), (p, arch)


def test_tiled_2d_gate_matches_python(engine):
    _check_tiled_2d(engine, _tiled_2d_shapes(), ("gfx942", "gfx950"))
    _check_tiled_2d(engine, _gate_problems(), _ARCHES)


@pytest.mark.parametrize("knobs", KNOB_SETTINGS[1:], ids=knob_setting_id)
def test_tiled_2d_gate_ignores_python_knobs(engine, knobs):
    _check_tiled_2d(engine, _knob_gate_shapes(), ("gfx942", "gfx950"), knobs)


def test_tiled_2d_admitted_problems_build(engine):
    """Every problem the C++ gate admits lowers through the C++ builder, from
    the spec the C++ selector builds; the gfx942 4-warp GQA cohort lowers
    through the 4-warp GQA builder."""
    seen = set()
    four_warp = 0
    for p, arch in itertools.product(_tiled_2d_shapes(), ("gfx942", "gfx950")):
        ok, _ = engine.unified_attention_supports_tiled_2d(asdict(p), arch)
        if not ok:
            continue
        spec = getattr(engine, f"{arch}_attn_tiled_spec_from_problem")(asdict(p), arch)
        if arch == "gfx942" and _gfx942_4warp_fast(p, arch):
            lower = engine.gfx942_attention_4warp_gqa_lower_llvm
            four_warp += 1
        else:
            lower = getattr(engine, f"{arch}_attention_tiled_2d_lower_llvm")
        key = (arch, lower.__name__, repr(sorted(spec.items())))
        if key in seen:
            continue
        seen.add(key)
        assert lower(spec, arch), (p, arch, spec)
    assert four_warp, "no 4-warp GQA problem was admitted"


def test_dropout_gates_match_python(engine):
    """Verdict and reason of every C++ gate on dropout problems, including the
    arch (gfx1250) the C++ tiled 2D gate refuses after the shared rejects."""
    for p, arch in itertools.product(
        _dropout_variants(), ("gfx942", "gfx950", "gfx1250")
    ):
        ok, reason = engine.unified_attention_supports_scalar(asdict(p), arch)
        assert (ok, reason) == _python_gate(supports_native_unified_attention, p, arch)
        _check_tiled_3d(engine, [(p, arch)])
        _check_tiled_2d(engine, [p], [arch])


def test_dropout_forms_are_exclusive(engine):
    """Python refuses both forms at construction (ValueError), so the dict is
    hand-built; every C++ gate gives that text."""
    d = {**asdict(_problem()), "dropout": True, "dropout_mask": True}
    for gate in (
        engine.unified_attention_supports_scalar,
        engine.unified_attention_supports_tiled_2d,
        engine.unified_attention_supports_tiled_3d,
    ):
        assert tuple(gate(d, "gfx942")) == (
            False,
            "dropout and dropout_mask are exclusive",
        )
