# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Selection of the tiled 2D ``use_boundary_tile_mask`` knob by the spec-selection layer.

The knob defaults on only for the gfx942 bodies an on-silicon A/B put ahead as a whole
cohort, keyed by the geometry the spec builders resolve (``_gfx942_2d_body``), the group
size, and for the windowed body the window width the cohort was measured at. It stays
off for gfx950, for every body that was not measured or did not qualify, for any spec
with softcap, ALiBi, QQ bias, FP8 K/V storage, an LSE output, a non-default mask or
64-bit KV addressing, for a waves-per-EU pin other than the measured one, for an
explicit hipcc backend, and for every cohort the 4-wave GQA builder takes (those
builders refuse the knob). The decision is part of the tiled cache key, so a knob-on
and a knob-off kernel never share a launcher.

A grid test holds every knob-on resolution to ``_GFX942_2D_BOUNDARY_TILE_MASK_BODIES``,
read from the spec the factory returns rather than from the selectors the predicate
reads, so a later change to a selector the predicate reads cannot move the knob onto an
unmeasured body. Host only: arch is pinned, no GPU or comgr is needed.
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


# One representative problem per adopted body and group size.
_ON = {
    "bf16-d64-b16-ring": _p(32, 4, 64, 16, "bf16", 1024),
    "bf16-d64-b32-ring": _p(64, 8, 64, 32, "bf16", 1024),
    "fp16-d64-b16-ring": _p(32, 4, 64, 16, "fp16", 1024),
    "fp16-d64-b32-ring": _p(64, 8, 64, 32, "fp16", 1024),
    "fp16-d64-b32-ring-ragged": _p(64, 8, 64, 32, "fp16", 1024, n=4),
    "fp16-d128-b16-ring-g4": _p(32, 8, 128, 16, "fp16", 1024, n=4),
    "fp16-d128-b16-ring-g1": _p(40, 40, 128, 16, "fp16", 1024),
    "fp16-d256-b16-window-wide-g1": _p(16, 16, 256, 16, "fp16", 4096, window=512),
    "fp16-d256-b16-window-narrow-g1": _p(16, 16, 256, 16, "fp16", 4096, window=256),
}

# Bodies and cells the knob stays off for, with the reason each one is out.
_OFF = {
    # An adopted body at a group size it was not measured at.
    "bf16-d64-b16-ring-g4": _p(32, 8, 64, 16, "bf16", 1024),
    "fp16-d64-b32-ring-g4": _p(32, 8, 64, 32, "fp16", 1024),
    "fp16-d128-b16-ring-g8": _p(64, 8, 128, 16, "fp16", 1024, n=4),
    "fp16-d256-b16-window-g4": _p(16, 4, 256, 16, "fp16", 4096, window=1024),
    # Measured and not ahead of the always-masked softmax on the pinned compiler.
    "fp16-d256-b16-window-wide-g8": _p(16, 2, 256, 16, "fp16", 4096, window=1024),
    "fp16-d256-b16-window-narrow-g8": _p(16, 2, 256, 16, "fp16", 4096, window=128),
    # An adopted body at a window width in between the two measured cohorts.
    "fp16-d256-b16-window-257": _p(16, 16, 256, 16, "fp16", 4096, window=257),
    "fp16-d256-b16-window-384": _p(16, 16, 256, 16, "fp16", 4096, window=384),
    "fp16-d256-b16-window-511": _p(16, 16, 256, 16, "fp16", 4096, window=511),
    # The same kernel at a block size it was measured at on one shape only.
    "fp16-d128-b64-ring": _p(40, 8, 128, 64, "fp16", 1024),
    # Bodies that were measured and did not qualify, or were not measured.
    "bf16-d128-b16-ring": _p(32, 8, 128, 16, "bf16", 1024, n=4),
    "fp16-d256-b16-causal": _p(16, 2, 256, 16, "fp16", 2048),
    "fp16-d256-b64-window": _p(16, 2, 256, 64, "fp16", 4096, window=1024),
    "bf16-d64-b16-window": _p(32, 4, 64, 16, "bf16", 2048, window=1024),
    "fp16-d64-b16-window": _p(32, 4, 64, 16, "fp16", 2048, window=1024),
    "fp16-d64-b16-sinks": _p(64, 8, 64, 16, "fp16", 1024, n=2, sinks=True),
    "fp16-d128-b16-window-sinks": _p(
        32, 8, 128, 16, "fp16", 2048, window=1024, sinks=True
    ),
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

# One adopted problem of each kind of body, for the guards that apply to all of them.
_GUARDED = (
    "fp16-d64-b16-ring",
    "fp16-d128-b16-ring-g4",
    "fp16-d256-b16-window-wide-g1",
)


@pytest.fixture(autouse=True)
def _pin_arch(monkeypatch):
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", _ARCH)


_spec_body = au._gfx942_2d_spec_body


def _knob(problem) -> bool:
    spec = au._tiled_spec_from_problem(problem, _ARCH)
    # The spec and the predicate are one decision.
    assert spec.use_boundary_tile_mask == au._enable_2d_boundary_tile_mask(
        problem, _ARCH
    )
    return spec.use_boundary_tile_mask


@pytest.mark.parametrize("name", _ON)
def test_adopted_body_resolves_knob_on(name):
    problem = _ON[name]
    assert problem.select_path(_ARCH) == "2d"
    spec = au._tiled_spec_from_problem(problem, _ARCH)
    assert spec.use_boundary_tile_mask is True
    assert spec.kernel_name().split("_").count("btm") == 1
    # The knob replaces the causal mask phase split rather than stacking on it.
    assert spec.use_causal_mask_phase_split is False
    # The table key is what the factory built, not only what the predicate computed.
    assert _spec_body(spec) == au._gfx942_2d_body(problem, _ARCH)
    # The K-ring bodies were measured only as exp2_fast kernels (both arms had it on),
    # so the knob must never resolve on for one that has lost that default.
    if spec.use_k_sliced_ring:
        assert spec.use_exp2_fast is True


def test_the_adopted_problems_cover_every_table_body():
    keys = {au._gfx942_2d_body(p, _ARCH) for p in _ON.values()}
    assert keys == set(au._GFX942_2D_BOUNDARY_TILE_MASK_BODIES)
    for key, groups in au._GFX942_2D_BOUNDARY_TILE_MASK_BODIES.items():
        reached = {
            p.num_queries_per_kv
            for p in _ON.values()
            if au._gfx942_2d_body(p, _ARCH) == key
        }
        assert reached == set(groups), key


@pytest.mark.parametrize("name", _OFF)
def test_unadopted_cell_resolves_knob_off(name):
    problem = _OFF[name]
    assert problem.select_path(_ARCH) == "2d"
    spec = au._tiled_spec_from_problem(problem, _ARCH)
    assert spec.use_boundary_tile_mask is False
    assert "btm" not in spec.kernel_name().split("_")


@pytest.mark.parametrize("feature", _FEATURES)
@pytest.mark.parametrize("name", _GUARDED)
def test_feature_specs_keep_the_knob_off(name, feature, monkeypatch):
    base = _ON[name]
    assert _knob(base) is True
    featured = dataclasses.replace(base, **_FEATURES[feature])
    # An fp8 problem has no gfx942 spec to build: judge the predicate itself.
    assert au._enable_2d_boundary_tile_mask(featured, _ARCH) is False
    # The explicit guard is what turns the knob off: with the body held at the
    # adopted one (a feature can also move the resolved body out of the table), the
    # predicate still refuses.
    adopted = au._gfx942_2d_body(base, _ARCH)
    monkeypatch.setattr(au, "_gfx942_2d_body", lambda *_: adopted)
    assert au._enable_2d_boundary_tile_mask(featured, _ARCH) is False


@pytest.mark.parametrize("pin", [1, 3, 4])
@pytest.mark.parametrize("name", _GUARDED)
def test_waves_per_eu_pin_keeps_the_knob_off(name, pin):
    """Every measured body ran at the default waves per EU: a pinned value builds a
    kernel nobody measured, so the knob stays off for it (and on at the pin that
    equals the default)."""
    base = _ON[name]
    assert au._select_2d_waves_per_eu(base, _ARCH) == 2
    pinned = dataclasses.replace(base, waves_per_eu=pin)
    spec = au._tiled_spec_from_problem(pinned, _ARCH)
    assert spec.waves_per_eu == pin
    assert spec.use_boundary_tile_mask is False
    assert _knob(dataclasses.replace(base, waves_per_eu=2)) is True


@pytest.mark.parametrize("name", _GUARDED)
def test_explicit_hipcc_backend_keeps_the_knob_off(name):
    """Every measured shape ran the LLVM backend; an explicit hipcc pin builds a
    kernel nobody measured, an explicit llvm pin changes nothing."""
    base = _ON[name]
    assert au._select_2d_compile_backend(base, _ARCH) == "llvm"
    assert _knob(dataclasses.replace(base, compile_backend="llvm")) is True
    assert _knob(dataclasses.replace(base, compile_backend="hipcc")) is False


def test_i64_kv_addressing_keeps_the_knob_off():
    problem = dataclasses.replace(_ON["fp16-d128-b16-ring-g4"], num_kv_blocks=1 << 24)
    assert au._enable_i64_kv_addr(problem)
    assert _knob(problem) is False


def test_4wave_gqa_cohorts_keep_the_knob_off():
    """The 4-wave GQA builders refuse the knob (they keep their own mask peel): the
    cohorts they take never resolve it on."""
    for problem in (
        _p(16, 2, 256, 16, "bf16", 4096),
        _p(32, 8, 128, 16, "bf16", 8192, window=4096),
        _p(32, 8, 128, 16, "fp16", 8192, window=4096),
    ):
        assert au._gfx942_4warp_fast(problem, _ARCH)
        assert au._enable_2d_boundary_tile_mask(problem, _ARCH) is False
        spec = asb._tiled_spec_from_problem(problem, _ARCH)
        assert spec.use_boundary_tile_mask is False


@pytest.mark.parametrize("arch", ["gfx950", "gfx1250", "gfx1201"])
def test_other_arches_never_resolve_the_knob(arch):
    for problem in _ON.values():
        assert au._enable_2d_boundary_tile_mask(problem, arch) is False


@pytest.mark.parametrize("name", sorted(_ON))
def test_pure_decode_batches_keep_the_knob_off(name):
    """The A/B measured prefill shapes only, and a decode problem resolves the same
    body (one valid row per q-block): the knob stays off for ``max_seqlen_q == 1``,
    which restores the stack base's selection for those shapes."""
    prefill = _ON[name]
    decode = dataclasses.replace(
        prefill,
        total_q=prefill.num_seqs,
        max_seqlen_q=1,
    )
    assert _knob(prefill) is True
    assert au._enable_2d_boundary_tile_mask(decode, _ARCH) is False
    assert _knob(decode) is False


def test_the_reviewed_decode_problem_resolves_the_knob_off():
    """A one-token windowed fp16 head size 256 batch resolves the adopted windowed body
    and must not take the knob."""
    problem = _p(16, 16, 256, 16, "fp16", 1, n=8, k=4096, window=128)
    assert au._gfx942_2d_body(problem, _ARCH) == au._gfx942_2d_body(
        _ON["fp16-d256-b16-window-narrow-g1"], _ARCH
    )
    assert au._enable_2d_boundary_tile_mask(problem, _ARCH) is False
    assert "btm" not in au._tiled_spec_from_problem(problem, _ARCH).kernel_name().split(
        "_"
    )


def test_window_width_decides_only_between_the_measured_cohorts():
    """A narrow window (at most 256 keys) and a wide one (at least 512) were measured;
    a width in between was not."""
    base = _ON["fp16-d256-b16-window-wide-g1"]
    for window in (1, 64, 128, 256, 512, 513, 1024, 4096):
        problem = dataclasses.replace(base, sliding_window=window)
        assert _knob(problem) is True, window
    for window in (257, 300, 384, 511):
        problem = dataclasses.replace(base, sliding_window=window)
        assert _knob(problem) is False, window


def test_decision_is_the_body_not_the_length_or_batch():
    """Every length and batch that resolves to an adopted body takes its decision."""
    for n, q in itertools.product((1, 2, 4, 16), (1024, 2048, 4096, 8192)):
        problem = _p(32, 4, 64, 16, "fp16", q, n=n)
        key = au._gfx942_2d_body(problem, _ARCH)
        groups = au._GFX942_2D_BOUNDARY_TILE_MASK_BODIES.get(key, ())
        assert au._enable_2d_boundary_tile_mask(problem, _ARCH) is (
            problem.num_queries_per_kv in groups
        )
        if key == au._gfx942_2d_body(_ON["fp16-d64-b16-ring"], _ARCH):
            assert _knob(problem) is True


def test_knob_on_resolves_only_adopted_bodies():
    """Every 2D problem on a grid of head sizes, block sizes, group sizes, lengths,
    batches, windows and sinks resolves the knob on exactly when its built spec is an
    adopted body at an adopted group size (and window width), and every adopted body is
    reached."""
    heads = (
        (64, 8),
        (32, 8),
        (32, 4),
        (16, 2),
        (16, 16),
        (32, 32),
        (8, 1),
        (40, 40),
        (28, 4),
        (40, 8),
    )
    table = au._GFX942_2D_BOUNDARY_TILE_MASK_BODIES
    reached = set()
    seen_off_body = set()
    seen_off_window = False
    seen_off_decode = False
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
        (1, 4),
        (1, 1024, 4096),
        (0, 128, 384, 1024),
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
            # A cell no kernel serves (the LDS budget resolver or the spec validator
            # refuses it): the dispatcher never builds it either. It is skipped only
            # when it fails with the boundary-mask selector off too; a request the
            # knob alone makes unbuildable fails this test.
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(au, "_enable_2d_boundary_tile_mask", lambda *_: False)
                patch.setattr(asb, "_enable_2d_boundary_tile_mask", lambda *_: False)
                try:
                    au._tiled_spec_from_problem(problem, _ARCH)
                except (ValueError, RuntimeError):
                    continue
            raise
        key = _spec_body(spec)
        assert key == au._gfx942_2d_body(problem, _ARCH), (problem, key)
        groups = table.get(key, ())
        in_gap = 256 < window < 512
        decode = q == 1
        expected = problem.num_queries_per_kv in groups and not in_gap and not decode
        assert spec.use_boundary_tile_mask is expected, (problem, key, groups)
        if expected:
            reached.add(key)
        elif key in table:
            if decode and not in_gap and problem.num_queries_per_kv in groups:
                seen_off_decode = True
            elif in_gap and problem.num_queries_per_kv in groups:
                seen_off_window = True
            else:
                seen_off_body.add(key)
    assert reached == set(table)
    assert seen_off_decode
    # The group lists and the window gap do bind: adopted bodies were also met at a
    # group size or window width they are not adopted at.
    assert seen_off_body
    assert seen_off_window


def test_knob_on_and_off_resolve_to_different_names_and_cache_keys(monkeypatch):
    """The dispatcher's resolved decision is part of the tiled cache key: a launcher
    cached for the knob-off kernel must not serve the knob-on request."""
    for name in _GUARDED:
        problem = _ON[name]
        on_key = au._tiled_cache_key(problem, _ARCH)
        on_spec = au._tiled_spec_from_problem(problem, _ARCH)
        assert on_spec.use_boundary_tile_mask is True

        with monkeypatch.context() as m:
            m.setattr(au, "_enable_2d_boundary_tile_mask", lambda *_: False)
            m.setattr(asb, "_enable_2d_boundary_tile_mask", lambda *_: False)
            off_key = au._tiled_cache_key(problem, _ARCH)
            off_spec = au._tiled_spec_from_problem(problem, _ARCH)

        assert on_key != off_key
        assert on_spec.kernel_name() == off_spec.kernel_name() + "_btm"
        assert dataclasses.replace(on_spec, use_boundary_tile_mask=False) == off_spec


def test_group_size_alone_moves_the_decision():
    """The d128 K-ring body resolves the same geometry at group 4 and group 8; it is
    adopted at group 4 only, so the group size alone decides the knob."""
    on = _ON["fp16-d128-b16-ring-g4"]
    off = _OFF["fp16-d128-b16-ring-g8"]
    assert au._gfx942_2d_body(on, _ARCH) == au._gfx942_2d_body(off, _ARCH)
    assert au._tiled_cache_key(on, _ARCH) != au._tiled_cache_key(off, _ARCH)
    assert _knob(on) is True and _knob(off) is False


def test_pack_time_predicate_ignores_the_knob():
    """``hkp_pack`` pre-flights a spec with ``supports_tiled_2d_spec``; the knob is
    legal on every adopted body, so the verdict does not depend on it."""
    from kernels.gfx942.attention_tiled_2d import supports_tiled_2d_spec

    for problem in list(_ON.values()) + list(_OFF.values()):
        spec = au._tiled_spec_from_problem(problem, _ARCH)
        flipped = dataclasses.replace(
            spec, use_boundary_tile_mask=not spec.use_boundary_tile_mask
        )
        assert supports_tiled_2d_spec(spec) == supports_tiled_2d_spec(flipped)
