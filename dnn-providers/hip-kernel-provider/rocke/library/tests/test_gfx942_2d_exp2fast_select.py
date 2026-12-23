# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Selection of the gfx942 tiled 2D ``use_exp2_fast`` knob by the spec-selection layer.

The knob defaults on only for the resolved bodies an on-silicon A/B put ahead as a
whole cohort, keyed by the geometry the spec builders resolve (``_gfx942_2d_body``)
and the group size where the body was measured at specific ones. It stays off for
the bodies that were measured and did not qualify, for every body that was not
measured, for any spec with softcap, ALiBi, QQ bias, FP8 K/V storage, an LSE output,
a non-default mask or 64-bit KV addressing, for a waves-per-EU pin other than the
measured one, for an explicit hipcc backend, and for every cohort the 4-wave GQA
builder takes. The decision is part of the tiled cache key, so a knob-on and a
knob-off kernel never share a launcher.

A grid test holds every knob-on resolution to ``_GFX942_2D_EXP2_FAST_BODIES``, built
from the spec the factory returns rather than from the selectors the predicate
reads, so a later change to a selector the predicate reads cannot move the knob onto
an unmeasured body. Host only: arch is pinned, no GPU or comgr is needed.
"""

from __future__ import annotations

import dataclasses
import itertools

import builders.common.attention_spec_builder as asb
import kernels.common.attention_unified as au
import pytest

_ARCH = "gfx942"


def _p(hq, hkv, d, bs, dtype, q, *, n=1, k=None, window=0, sinks=False, **kw):
    """A paged unified request: ``n`` sequences of ``q`` query rows over ``k`` keys."""
    k = q if k is None else k
    fields = dict(
        total_q=n * q,
        num_seqs=n,
        num_query_heads=hq,
        num_kv_heads=hkv,
        head_size=d,
        block_size=bs,
        max_seqlen_q=q,
        max_seqlen_k=k,
        dtype=dtype,
        sliding_window=window,
        use_sinks=sinks,
        num_cus=304,
        num_kv_blocks=n * -(-k // bs) + 8,
    )
    fields.update(kw)
    return au.UnifiedAttentionProblem(**fields)


def _dec(hq, hkv, d, bs, dtype, *, n=8, k=256):
    """One-token queries over a paged context."""
    return _p(hq, hkv, d, bs, dtype, 1, n=n, k=k)


# One representative problem per adopted body, in the order of the table.
_ON = {
    "bf16-d128-b16-regp-nw2": _p(32, 8, 128, 16, "bf16", 512),
    "bf16-d128-b64-regp-nw2": _p(32, 8, 128, 64, "bf16", 512),
    "bf16-d128-b64-sinks": _p(32, 8, 128, 64, "bf16", 1024, sinks=True),
    "bf16-d128-b16-wide-k1buf": _p(32, 8, 128, 16, "bf16", 1024),
    "bf16-d64-b64-regp-nw1-decode": _dec(64, 8, 64, 64, "bf16"),
    "bf16-d64-b16-regp-t16": _p(32, 4, 64, 16, "bf16", 512),
    "bf16-d64-b32-regp-t32": _p(64, 8, 64, 32, "bf16", 512),
    "bf16-d64-b16-regp-sinks": _p(64, 8, 64, 16, "bf16", 1024, sinks=True),
    "bf16-d64-b16-sinks-nw4": _p(64, 8, 64, 16, "bf16", 1024, n=2, sinks=True),
    "bf16-d64-b16-sinks-window": _p(
        64, 8, 64, 16, "bf16", 1024, window=128, sinks=True
    ),
    "bf16-d64-b16-window-g4": _p(32, 8, 64, 16, "bf16", 2048, window=1024),
    "bf16-d64-b16-ring": _p(32, 4, 64, 16, "bf16", 1024),
    "bf16-d64-b32-ring": _p(64, 8, 64, 32, "bf16", 1024),
    "fp16-d128-b16-nw2": _p(32, 8, 128, 16, "fp16", 512),
    "fp16-d128-b64-nw2": _p(32, 8, 128, 64, "fp16", 512),
    "fp16-d128-b64-sinks": _p(32, 8, 128, 64, "fp16", 1024, sinks=True),
    "fp16-d128-b64-wide-decode": _dec(32, 8, 128, 64, "fp16"),
    "fp16-d128-b16-ring": _p(32, 8, 128, 16, "fp16", 1024, n=4),
    "fp16-d128-b64-ring": _p(40, 8, 128, 64, "fp16", 1024),
    "fp16-d256-b16-nw1": _p(16, 2, 256, 16, "fp16", 2048),
    "fp16-d64-b16-nw2-t16": _p(32, 4, 64, 16, "fp16", 512),
    "fp16-d64-b32-nw2-t32": _p(64, 8, 64, 32, "fp16", 512),
    "fp16-d64-b16-sinks-nw4": _p(64, 8, 64, 16, "fp16", 1024, n=2, sinks=True),
    "fp16-d64-b16-window-g4": _p(32, 8, 64, 16, "fp16", 2048, window=1024),
    "fp16-d64-b64-wide-decode": _dec(64, 8, 64, 64, "fp16"),
    "fp16-d64-b16-ring": _p(32, 4, 64, 16, "fp16", 1024),
    "fp16-d64-b32-ring": _p(64, 8, 64, 32, "fp16", 1024),
}

# Bodies the knob stays off for, with the reason each one is out.
_OFF = {
    # Measured and not adopted: some shapes of the body were behind.
    "bf16-d128-b64-wide-k1buf": _p(32, 8, 128, 64, "bf16", 1024),
    "bf16-d128-b64-regp-nw1": _p(32, 32, 128, 64, "bf16", 512),
    "bf16-d128-b64-regp-nw1-g4": _dec(32, 8, 128, 64, "bf16"),
    # Ahead on the LLVM 22 sweep, behind on the pinned CI compiler (LLVM 24).
    "bf16-d128-b16-regp-nw1": _p(32, 32, 128, 16, "bf16", 512),
    "fp16-d64-b16-sinks-window-nw4": _p(
        64, 8, 64, 16, "fp16", 1024, window=128, sinks=True
    ),
    # An adopted body at a group size it was not measured at.
    "bf16-d128-b16-wide-k1buf-g8": _p(64, 8, 128, 16, "bf16", 1024),
    "bf16-d128-b64-sinks-g16": _p(128, 8, 128, 64, "bf16", 1024, sinks=True),
    "fp16-d128-b16-ring-g8": _p(64, 8, 128, 16, "fp16", 1024, n=4),
    "bf16-d64-b16-window-g8": _p(64, 8, 64, 16, "bf16", 2048, window=1024),
    "fp16-d64-b16-window-g8": _p(64, 8, 64, 16, "fp16", 2048, window=1024),
    "fp16-d128-b16-nw2-g8": _p(64, 8, 128, 16, "fp16", 512),
    "bf16-d64-b32-ring-g4": _p(32, 8, 64, 32, "bf16", 1024),
    # Bodies that were not measured.
    "bf16-d128-b32-small-tile": _p(32, 8, 128, 32, "bf16", 1024),
    "fp16-d128-window-nw2": _p(32, 8, 128, 16, "fp16", 2048, window=4096),
    "bf16-d192-wide": _p(96, 96, 192, 16, "bf16", 1024),
    "fp16-d256-b64": _p(16, 2, 256, 64, "fp16", 2048),
}

# Features whose timing was not measured: each turns the knob off on a body it is
# otherwise on for.
_FEATURES = {
    "alibi": dict(use_alibi=True),
    "qq-bias": dict(use_qq_bias=True),
    "softcap": dict(softcap=30.0),
    "fp8-kv": dict(use_fp8=True),
    "emit-lse": dict(emit_lse=True),
    "top-left": dict(causal_top_left=True),
    "right-bound": dict(right_bound=1),
}


@pytest.fixture(autouse=True)
def _pin_arch(monkeypatch):
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", _ARCH)


_spec_body = au._gfx942_2d_spec_body


def _knob(problem) -> bool:
    spec = au._tiled_spec_from_problem(problem, _ARCH)
    # The spec and the predicate are one decision.
    assert spec.use_exp2_fast == au._enable_2d_exp2_fast(problem, _ARCH)
    return spec.use_exp2_fast


@pytest.mark.parametrize("name", _ON)
def test_adopted_body_resolves_knob_on(name):
    problem = _ON[name]
    assert problem.select_path(_ARCH) == "2d"
    spec = au._tiled_spec_from_problem(problem, _ARCH)
    assert spec.use_exp2_fast is True
    assert spec.kernel_name().split("_").count("e2f") == 1
    # The table key is what the factory built, not only what the predicate computed.
    assert _spec_body(spec) == au._gfx942_2d_body(problem, _ARCH)


def test_the_adopted_problems_cover_every_table_body_once():
    keys = [au._gfx942_2d_body(p, _ARCH) for p in _ON.values()]
    assert len(set(keys)) == len(keys)
    assert set(keys) == set(au._GFX942_2D_EXP2_FAST_BODIES)


@pytest.mark.parametrize("name", _OFF)
def test_unadopted_body_resolves_knob_off(name):
    problem = _OFF[name]
    assert problem.select_path(_ARCH) == "2d"
    spec = au._tiled_spec_from_problem(problem, _ARCH)
    assert spec.use_exp2_fast is False
    assert "e2f" not in spec.kernel_name().split("_")


@pytest.mark.parametrize("feature", _FEATURES)
@pytest.mark.parametrize(
    "name", ["bf16-d128-b64-regp-nw2", "fp16-d128-b64-nw2", "fp16-d64-b16-ring"]
)
def test_feature_specs_keep_the_knob_off(name, feature, monkeypatch):
    base = _ON[name]
    assert _knob(base) is True
    featured = dataclasses.replace(base, **_FEATURES[feature])
    # An fp8 problem has no gfx942 spec to build: judge the predicate itself.
    assert au._enable_2d_exp2_fast(featured, _ARCH) is False
    # The explicit guard is what turns the knob off: with the body held at the
    # adopted one (a feature can also move the resolved body out of the table), the
    # predicate still refuses.
    adopted = au._gfx942_2d_body(base, _ARCH)
    monkeypatch.setattr(au, "_gfx942_2d_body", lambda *_: adopted)
    assert au._enable_2d_exp2_fast(featured, _ARCH) is False


@pytest.mark.parametrize("pin", [1, 3, 4])
@pytest.mark.parametrize(
    "name", ["bf16-d128-b64-regp-nw2", "fp16-d128-b64-nw2", "fp16-d64-b16-ring"]
)
def test_waves_per_eu_pin_keeps_the_knob_off(name, pin):
    """Every measured body ran at the default waves per EU: a pinned value builds a
    kernel nobody measured, so the knob stays off for it (and on at the pin that
    equals the default)."""
    base = _ON[name]
    assert au._select_2d_waves_per_eu(base, _ARCH) == 2
    pinned = dataclasses.replace(base, waves_per_eu=pin)
    spec = au._tiled_spec_from_problem(pinned, _ARCH)
    assert spec.waves_per_eu == pin
    assert spec.use_exp2_fast is False
    same = dataclasses.replace(base, waves_per_eu=2)
    assert _knob(same) is True


@pytest.mark.parametrize(
    "name", ["bf16-d128-b64-regp-nw2", "fp16-d128-b64-nw2", "fp16-d64-b16-ring"]
)
def test_explicit_hipcc_backend_keeps_the_knob_off(name):
    """Every measured shape ran the LLVM backend; an explicit hipcc pin builds a
    kernel nobody measured, an explicit llvm pin changes nothing."""
    base = _ON[name]
    assert au._select_2d_compile_backend(base, _ARCH) == "llvm"
    assert _knob(dataclasses.replace(base, compile_backend="llvm")) is True
    assert _knob(dataclasses.replace(base, compile_backend="hipcc")) is False


def test_i64_kv_addressing_keeps_the_knob_off():
    problem = dataclasses.replace(_ON["fp16-d128-b64-nw2"], num_kv_blocks=1 << 24)
    assert au._enable_i64_kv_addr(problem)
    assert _knob(problem) is False


def test_4wave_gqa_cohorts_keep_the_knob_off():
    """The 4-wave GQA builder shares the main spec's kernel name and emits
    ``exp2_fast`` itself: a knob-on spec there would rename a kernel that does not
    change."""
    for problem in (
        _p(16, 2, 256, 16, "bf16", 4096),
        _p(32, 8, 128, 16, "bf16", 8192, window=4096),
        _p(32, 8, 128, 16, "fp16", 8192, window=4096),
    ):
        assert au._gfx942_4warp_fast(problem, _ARCH)
        assert au._enable_2d_exp2_fast(problem, _ARCH) is False
        assert asb._tiled_spec_from_problem(problem, _ARCH).use_exp2_fast is False


def test_no_request_routed_to_the_4wave_builder_resolves_the_knob():
    """Over a grid of head sizes, block sizes, group sizes, windows and batches, every
    request that routes to a 4-wave GQA builder resolves a knob-off spec and builds
    on it. The builders refuse a knob-on spec (``test_attention_4warp_gqa_cpp_parity``
    holds both engines to the same refusal), so no factory route reaches that
    refusal; the 4-wave candidate of the tuning space reads no knob axis either."""
    seen = set()
    for dtype, head_size, block_size, (nq, nkv), window, n in itertools.product(
        ("bf16", "fp16"),
        (64, 128, 192, 256),
        (16, 32, 64),
        ((32, 8), (16, 2), (40, 8), (8, 8), (64, 8), (128, 8)),
        (0, 128, 1024, 4096),
        (1, 4),
    ):
        problem = _p(nq, nkv, head_size, block_size, dtype, 2048, n=n, window=window)
        if not au._gfx942_4warp_fast(problem, _ARCH):
            continue
        assert au._enable_2d_exp2_fast(problem, _ARCH) is False, problem
        spec = au._tiled_spec_from_problem(problem, _ARCH)
        assert spec.use_exp2_fast is False, problem
        key = repr(sorted(dataclasses.asdict(spec).items()))
        if key in seen:
            continue
        seen.add(key)
        kernel = au._tiled_2d_kernel(problem, _ARCH)
        assert "e2f" not in kernel.name.split("_"), problem
    assert len(seen) >= 6


@pytest.mark.parametrize("arch", ["gfx1250", "gfx1201"])
def test_other_arches_never_resolve_the_knob(arch):
    """The knob stays off. The generic builder serves gfx1201 too (its spec class
    declares the field, off); gfx1250's spec class has no such field and its spec is
    built before the generic builder is reached."""
    for problem in _ON.values():
        assert au._enable_2d_exp2_fast(problem, arch) is False
    if arch == "gfx1201":
        for problem in _ON.values():
            spec = au._tiled_spec_from_problem(problem, arch)
            assert spec.use_exp2_fast is False


def test_decision_is_the_body_not_the_length_or_batch():
    """Every length and batch that resolves to an adopted body takes its decision."""
    for n, q in itertools.product((1, 2, 4, 16), (1024, 2048, 4096, 8192)):
        problem = _p(32, 4, 64, 16, "fp16", q, n=n)
        key = au._gfx942_2d_body(problem, _ARCH)
        assert au._enable_2d_exp2_fast(problem, _ARCH) is (
            key in au._GFX942_2D_EXP2_FAST_BODIES
        )
        if key == au._gfx942_2d_body(_ON["fp16-d64-b16-ring"], _ARCH):
            assert _knob(problem) is True


def test_knob_on_resolves_only_adopted_bodies():
    """Every 2D problem on a grid of head sizes, block sizes, group sizes, lengths,
    batches, windows and sinks resolves the knob on exactly when its built spec is an
    adopted body at an adopted group size, and every adopted body is reached."""
    heads = (
        (64, 8),
        (32, 8),
        (32, 4),
        (16, 2),
        (32, 32),
        (8, 1),
        (40, 40),
        (128, 8),
        (28, 4),
        (40, 8),
        (64, 4),
        (16, 16),
    )
    table = au._GFX942_2D_EXP2_FAST_BODIES
    reached = set()
    seen_off_body = set()
    for (
        dtype,
        head_size,
        block_size,
        (nq, nkv),
        num_seqs,
        q,
        window,
        sinks,
    ) in itertools.product(
        ("bf16", "fp16"),
        (64, 128, 256),
        (16, 32, 64),
        heads,
        (1, 4, 16),
        (1, 256, 512, 768, 1024, 4096),
        (0, 128),
        (False, True),
    ):
        problem = _p(
            nq,
            nkv,
            head_size,
            block_size,
            dtype,
            q,
            n=num_seqs,
            k=q if q > 1 else 512,
            window=window,
            sinks=sinks,
        )
        if problem.select_path(_ARCH) != "2d" or au._gfx942_4warp_fast(problem, _ARCH):
            continue
        try:
            spec = au._tiled_spec_from_problem(problem, _ARCH)
        except (ValueError, RuntimeError):
            # A cell no kernel serves (the LDS budget resolver or the spec
            # validator refuses it): the dispatcher never builds it either.
            continue
        key = _spec_body(spec)
        assert key == au._gfx942_2d_body(problem, _ARCH), (problem, key)
        groups = table.get(key, ())
        expected = groups is None or problem.num_queries_per_kv in groups
        assert spec.use_exp2_fast is expected, (problem, key, groups)
        if expected:
            reached.add(key)
        elif key in table:
            seen_off_body.add(key)
    assert reached == set(table)
    # The group lists do bind: some adopted bodies were also met at a group size they
    # are not adopted at.
    assert seen_off_body


def test_knob_on_and_off_resolve_to_different_names_and_cache_keys(monkeypatch):
    """The dispatcher's resolved decision is part of the tiled cache key: a launcher
    cached for the knob-off kernel must not serve the knob-on request."""
    for name in (
        "bf16-d128-b16-wide-k1buf",
        "fp16-d64-b16-ring",
        "fp16-d64-b32-nw2-t32",
    ):
        problem = _ON[name]
        on_key = au._tiled_cache_key(problem, _ARCH)
        on_spec = au._tiled_spec_from_problem(problem, _ARCH)
        assert on_spec.use_exp2_fast is True

        with monkeypatch.context() as m:
            m.setattr(au, "_enable_2d_exp2_fast", lambda *_, **__: False)
            m.setattr(asb, "_enable_2d_exp2_fast", lambda *_, **__: False)
            # The boundary-tile-mask default is on for some of these bodies; it is a
            # separate knob, so the off arm holds it off and the on arm's spec is
            # compared with it off too.
            m.setattr(au, "_enable_2d_boundary_tile_mask", lambda *_: False)
            m.setattr(asb, "_enable_2d_boundary_tile_mask", lambda *_: False)
            off_key = au._tiled_cache_key(problem, _ARCH)
            off_spec = au._tiled_spec_from_problem(problem, _ARCH)

        assert on_key != off_key
        on_only = dataclasses.replace(on_spec, use_boundary_tile_mask=False)
        assert on_only.kernel_name() == off_spec.kernel_name() + "_e2f"
        assert dataclasses.replace(on_only, use_exp2_fast=False) == off_spec


def test_group_size_alone_moves_the_decision():
    """The window body resolves the same geometry at group 4 and group 8; it is
    adopted at group 4 only, so the group size alone decides the knob."""
    on = _ON["bf16-d64-b16-window-g4"]
    off = _OFF["bf16-d64-b16-window-g8"]
    assert au._gfx942_2d_body(on, _ARCH) == au._gfx942_2d_body(off, _ARCH)
    assert au._tiled_cache_key(on, _ARCH) != au._tiled_cache_key(off, _ARCH)
    assert _knob(on) is True and _knob(off) is False


def test_pack_time_predicate_ignores_the_knob():
    """``hkp_pack`` pre-flights a spec with ``supports_tiled_2d_spec``; the knob is
    legal on every body, so the verdict does not depend on it."""
    from kernels.gfx942.attention_tiled_2d import supports_tiled_2d_spec

    for problem in list(_ON.values()) + list(_OFF.values()):
        spec = au._tiled_spec_from_problem(problem, _ARCH)
        flipped = dataclasses.replace(spec, use_exp2_fast=not spec.use_exp2_fast)
        assert supports_tiled_2d_spec(spec) == supports_tiled_2d_spec(flipped)
