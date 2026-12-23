# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""Selection of the gfx950 tiled 2D ``use_exp2_fast`` knob by the spec-selection layer.

The knob defaults on only for the kernel bodies an on-silicon A/B put ahead, chosen
by the resolved spec body: the single-sequence softmax-MFMA interleave body at head
size 128 (bf16 and fp16), the head size 64 bf16 transposed combo bodies that were
measured, and the register-P body at one-token queries (head sizes 64, 128, 256).
It stays off for every body that was not measured, for head size 128 multi-sequence
prefill, head size 256 prefill, and any spec with softcap, ALiBi, QQ bias, additive
bias, FP8 K/V storage, an LSE output or a non-default mask. The decision is part of
the tiled cache key, so a knob-on and a knob-off kernel never share a launcher.
``_MEASURED_BODIES`` lists the bodies that were measured; a grid test holds every
knob-on resolution to that list, so a later change to the tile, combo or register-P
selectors the predicate reads cannot move the knob onto an unmeasured body.
Host only: arch is passed explicitly, no GPU or comgr is needed.
"""

from __future__ import annotations

import dataclasses
import itertools
import re

import builders.common.attention_spec_builder as asb
import kernels.common.attention_unified as au
import pytest


def _problem(**kw):
    fields = dict(
        total_q=4096,
        num_seqs=1,
        num_query_heads=32,
        num_kv_heads=8,
        head_size=128,
        block_size=16,
        max_seqlen_q=4096,
        max_seqlen_k=4096,
        dtype="bf16",
    )
    fields.update(kw)
    return au.UnifiedAttentionProblem(**fields)


def _decode(**kw):
    """A short decode over a paged context: ``num_seqs`` one-token queries."""
    fields = dict(
        total_q=64,
        num_seqs=64,
        max_seqlen_q=1,
        max_seqlen_k=256,
    )
    fields.update(kw)
    return _problem(**fields)


# The cohorts the knob is on for: one representative resolved body each.
_ON = {
    "d128-single-seq-interleave-bf16": _problem(),
    "d128-single-seq-interleave-fp16": _problem(dtype="fp16", block_size=64),
    "d128-single-seq-interleave-window": _problem(
        total_q=8192, max_seqlen_q=8192, max_seqlen_k=8192, sliding_window=4096
    ),
    "d128-interleave-block64": _problem(block_size=64),
    "d64-combo": _problem(
        head_size=64,
        block_size=32,
        num_query_heads=64,
        num_seqs=4,
        total_q=2048,
        max_seqlen_q=512,
    ),
    "d64-combo-single-seq": _problem(head_size=64, block_size=32, num_query_heads=64),
    "d64-sinks-window": _problem(
        head_size=64,
        num_query_heads=64,
        use_sinks=True,
        sliding_window=128,
        block_size=16,
    ),
    "d64-sinks-no-window": _problem(
        head_size=64, num_query_heads=64, use_sinks=True, block_size=16
    ),
    "d64-short-decode": _decode(head_size=64, num_query_heads=64),
    "d128-register-p-decode": _decode(block_size=64),
    "d256-register-p-decode": _decode(
        head_size=256, block_size=64, num_query_heads=16, num_kv_heads=2
    ),
}

# Cohorts the knob stays off for, with the reason each one is out.
_OFF = {
    "d128-multi-seq-prefill": _problem(
        num_seqs=4, total_q=4096, max_seqlen_q=1024, max_seqlen_k=1024
    ),
    "d256-prefill": _problem(head_size=256, block_size=64, num_query_heads=16),
    "d64-fp16": _problem(head_size=64, num_query_heads=64, block_size=16, dtype="fp16"),
    "d128-fp16-decode": _decode(block_size=64, dtype="fp16"),
    "d192-interleave": _problem(head_size=192, num_query_heads=96, num_kv_heads=96),
    # Bodies the A/B never ran, each one a kernel the knob would otherwise reach.
    "d64-b16-multi-seq-hipcc": _problem(
        head_size=64,
        num_query_heads=64,
        num_seqs=4,
        total_q=4096,
        max_seqlen_q=1024,
        max_seqlen_k=1024,
    ),
    "d64-sinks-window-multi-seq": _problem(
        head_size=64,
        num_query_heads=64,
        num_seqs=16,
        total_q=16384,
        max_seqlen_q=1024,
        max_seqlen_k=1024,
        use_sinks=True,
        sliding_window=128,
    ),
    "d64-mha": _problem(
        head_size=64,
        num_query_heads=32,
        num_kv_heads=32,
        total_q=2048,
        max_seqlen_q=2048,
        max_seqlen_k=2048,
    ),
    "d64-combo-sinks": _problem(
        head_size=64, block_size=32, num_query_heads=64, use_sinks=True
    ),
    "d64-combo-window": _problem(
        head_size=64, block_size=32, num_query_heads=64, sliding_window=512
    ),
    "d128-register-p-short-prefill": _problem(
        total_q=2048, max_seqlen_q=256, max_seqlen_k=256, num_seqs=8
    ),
    "d128-register-p-tiny-prefill": _problem(
        total_q=256, max_seqlen_q=128, max_seqlen_k=128, num_seqs=2
    ),
    "d128-interleave-sinks-bf16": _problem(use_sinks=True),
    "d128-interleave-sinks-fp16": _problem(use_sinks=True, dtype="fp16"),
    "d128-interleave-window-fp16": _problem(dtype="fp16", sliding_window=4096),
    "d128-interleave-top-left": _problem(causal_top_left=True),
    "d128-interleave-right-bound": _problem(right_bound=1),
    "d128-interleave-window-block64-bf16": _problem(
        block_size=64,
        total_q=8192,
        max_seqlen_q=8192,
        max_seqlen_k=8192,
        sliding_window=4096,
    ),
    "d128-interleave-window-group8": _problem(
        num_query_heads=64,
        total_q=8192,
        max_seqlen_q=8192,
        max_seqlen_k=8192,
        sliding_window=4096,
    ),
    "d128-interleave-fp16-block16": _problem(dtype="fp16"),
    "d128-interleave-i64-kv": _problem(num_kv_blocks=1 << 21),
    "d64-sinks-no-window-tile128": _problem(
        head_size=64,
        num_query_heads=32,
        num_kv_heads=4,
        use_sinks=True,
        total_q=2048,
        max_seqlen_q=2048,
        max_seqlen_k=4096,
    ),
    "d128-decode-group8": _decode(block_size=64, num_query_heads=64),
    "d64-decode-mha": _decode(head_size=64, num_kv_heads=32),
    "d256-decode-group4": _decode(
        head_size=256, block_size=64, num_query_heads=32, num_kv_heads=8
    ),
    "d128-decode-block16": _decode(),
    "d256-decode-block16": _decode(head_size=256, num_query_heads=16, num_kv_heads=2),
}

# Kernel names (without the ``rocke_uattn2d_tiled_`` prefix and the ``e2f`` tag) of
# the bodies the A/B measured and adopted. The group size of the head size 128
# interleave bodies is a wildcard: it was measured at 1, 4, 5, 7, 8 and 16 and the
# knob was ahead at every one.
_COMBO_TAIL = "w4_mw32_mfma32_stqk_s1_mask1_hlpv_skipqreg_mlim"
_MEASURED_BODIES = [
    re.compile(p)
    for p in (
        rf"d128_b16_t32_g\d+_bf16_{_COMBO_TAIL}_smxil1",
        rf"d128_b64_t128_g\d+_(bf16|fp16)_{_COMBO_TAIL}_ksb_smxil1",
        r"d128_b16_t64_g4_bf16_sw_w4_mw32_mfma32_stqk_hlpv_smxil1",
        r"d64_b16_t32_g8_bf16_regpv",
        r"d128_b64_t128_g4_bf16_regpv",
        r"d256_b64_t128_g8_bf16_ksb_regpv",
        r"d64_b16_t128_g8_bf16_sinks_sw_w4_mw32_mfma32_stqk_s1_hlpv_(earlyv|vdbuf)",
        rf"d64_b16_t64_g8_bf16_sinks_{_COMBO_TAIL}_(earlyv|vdbuf)",
        rf"d64_b32_t128_g8_bf16_{_COMBO_TAIL}_(earlyv|vdbuf)",
        rf"d64_b32_t64_g8_bf16_{_COMBO_TAIL}",
        rf"d64_b32_t64_g8_h64kv8_bf16_{_COMBO_TAIL}_fastkvdesc(_earlyv|_vdbuf)?",
    )
]

# Features whose timing was not measured: each turns the knob off on a body it is
# otherwise on for.
_FEATURES = {
    "alibi": dict(use_alibi=True),
    "qq-bias": dict(use_qq_bias=True),
    "additive-bias": dict(use_additive_bias=True),
    "softcap": dict(softcap=30.0),
    "fp8-kv": dict(use_fp8=True),
    "emit-lse": dict(emit_lse=True),
}


@pytest.fixture(autouse=True)
def _pin_arch(monkeypatch):
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", "gfx950")


def _knob(problem) -> bool:
    spec = au._tiled_spec_from_problem(problem, "gfx950")
    # The spec and the predicate are one decision.
    assert spec.use_exp2_fast == au._enable_2d_exp2_fast(problem, "gfx950")
    return spec.use_exp2_fast


@pytest.mark.parametrize("name", _ON)
def test_cohort_resolves_knob_on(name):
    spec = au._tiled_spec_from_problem(_ON[name], "gfx950")
    assert spec.use_exp2_fast is True
    assert spec.kernel_name().split("_").count("e2f") == 1


@pytest.mark.parametrize("name", _OFF)
def test_unmeasured_cohort_resolves_knob_off(name):
    spec = au._tiled_spec_from_problem(_OFF[name], "gfx950")
    assert spec.use_exp2_fast is False
    assert "e2f" not in spec.kernel_name().split("_")


@pytest.mark.parametrize("feature", _FEATURES)
@pytest.mark.parametrize("name", ["d128-single-seq-interleave-bf16", "d64-combo"])
def test_feature_specs_keep_the_knob_off(name, feature):
    base = _ON[name]
    assert _knob(base) is True
    featured = dataclasses.replace(base, **_FEATURES[feature])
    assert _knob(featured) is False


@pytest.mark.parametrize(
    "pin",
    [
        {"waves_per_eu": 1},
        {"waves_per_eu": 2},
        {"compile_backend": "llvm"},
        {"compile_backend": "hipcc"},
    ],
    ids=["wpe1", "wpe2", "llvm", "hipcc"],
)
@pytest.mark.parametrize("name", _ON)
def test_a_pinned_wave_hint_or_backend_keeps_the_knob_off(name, pin):
    """The A/B ran every body with the selector's own wave hint and compile route,
    so a caller that pins either gets the guarded form, on every default-on body."""
    base = _ON[name]
    assert _knob(base) is True
    spec = au._tiled_spec_from_problem(dataclasses.replace(base, **pin), "gfx950")
    assert spec.use_exp2_fast is False
    assert "e2f" not in spec.kernel_name().split("_")


@pytest.mark.parametrize("name", ["d64-short-decode", "d256-register-p-decode"])
def test_decode_feature_specs_keep_the_knob_off(name):
    for feature in ("alibi", "emit-lse"):
        featured = dataclasses.replace(_ON[name], **_FEATURES[feature])
        assert _knob(featured) is False


@pytest.mark.parametrize("arch", ["gfx942", "gfx1250"])
def test_other_arches_never_resolve_the_knob(arch):
    for problem in _ON.values():
        assert au._enable_2d_exp2_fast(problem, arch) is False


def test_combo_decision_is_the_body_not_the_length():
    """Every length that resolves to the head size 64 block size 32 combo takes the
    same decision, single and multi-sequence alike."""
    for num_seqs in (1, 4):
        for max_seqlen_q in (257, 512, 4096, 32768):
            problem = _problem(
                head_size=64,
                block_size=32,
                num_query_heads=64,
                num_seqs=num_seqs,
                total_q=max_seqlen_q * num_seqs,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_q,
            )
            assert au._enable_combo_2d(problem, "gfx950")
            assert au._enable_2d_exp2_fast(problem, "gfx950") is True


def test_i64_kv_problem_is_really_i64():
    assert au._enable_i64_kv_addr(_OFF["d128-interleave-i64-kv"])


def test_knob_on_resolves_only_measured_bodies():
    """Every 2D problem on a grid of head sizes, block sizes, group sizes, lengths,
    sequence counts, windows and sinks that resolves the knob on lands on a body the
    A/B measured, and every measured body is reached."""
    heads = (
        (64, 8),
        (32, 8),
        (32, 4),
        (16, 2),
        (32, 32),
        (64, 4),
        (16, 16),
        (8, 1),
        (128, 8),
        (40, 40),
        (64, 16),
    )
    reached = set()
    unmeasured = {}
    for (
        dtype,
        head_size,
        block_size,
        (nq, nkv),
        num_seqs,
        q,
        k,
        window,
        sinks,
        cus,
    ) in itertools.product(
        ("bf16", "fp16"),
        (64, 128, 256),
        (16, 32, 64),
        heads,
        (1, 4, 64),
        (1, 16, 128, 512, 2048, 8192),
        (256, 4096, 8192),
        (0, 128, 4096),
        (False, True),
        (256, 304),
    ):
        if k < q:
            continue
        problem = au.UnifiedAttentionProblem(
            total_q=q * num_seqs,
            num_seqs=num_seqs,
            num_query_heads=nq,
            num_kv_heads=nkv,
            head_size=head_size,
            block_size=block_size,
            max_seqlen_q=q,
            max_seqlen_k=k,
            dtype=dtype,
            sliding_window=window,
            use_sinks=sinks,
            num_cus=cus,
            num_kv_blocks=num_seqs * -(-k // block_size) + 8,
        )
        if problem.select_path("gfx950") != "2d":
            continue
        if not au._enable_2d_exp2_fast(problem, "gfx950"):
            continue
        spec = au._tiled_spec_from_problem(problem, "gfx950")
        body = spec.kernel_name().removeprefix("rocke_uattn2d_tiled_")
        body = body.removesuffix("_e2f")
        matches = [i for i, rx in enumerate(_MEASURED_BODIES) if rx.fullmatch(body)]
        if matches:
            reached.add(matches[0])
        else:
            unmeasured[body] = problem
    assert not unmeasured, sorted(unmeasured)
    assert reached == set(range(len(_MEASURED_BODIES)))


def test_knob_on_and_off_resolve_to_different_names_and_cache_keys(monkeypatch):
    """The dispatcher's resolved decision is part of the tiled cache key: a launcher
    cached for the knob-off kernel must not serve the knob-on request."""
    problem = _ON["d128-single-seq-interleave-bf16"]
    on_key = au._tiled_cache_key(problem, "gfx950")
    on_spec = au._tiled_spec_from_problem(problem, "gfx950")

    monkeypatch.setattr(au, "_enable_2d_exp2_fast", lambda *_, **__: False)
    monkeypatch.setattr(asb, "_enable_2d_exp2_fast", lambda *_, **__: False)
    off_key = au._tiled_cache_key(problem, "gfx950")
    off_spec = au._tiled_spec_from_problem(problem, "gfx950")

    assert on_key != off_key
    assert on_spec.kernel_name() == off_spec.kernel_name() + "_e2f"
    assert dataclasses.replace(on_spec, use_exp2_fast=False) == off_spec


def test_pack_time_predicate_ignores_the_knob():
    """``hkp_pack`` pre-flights a spec with ``supports_tiled_2d_spec``; the knob is
    legal on every body, so the verdict does not depend on it."""
    from kernels.gfx950.attention_tiled_2d import supports_tiled_2d_spec

    for problem in list(_ON.values()) + list(_OFF.values()):
        spec = au._tiled_spec_from_problem(problem, "gfx950")
        flipped = dataclasses.replace(spec, use_exp2_fast=not spec.use_exp2_fast)
        assert supports_tiled_2d_spec(spec) == supports_tiled_2d_spec(flipped)
