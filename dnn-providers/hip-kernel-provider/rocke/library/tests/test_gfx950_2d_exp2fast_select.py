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
Host only: arch is passed explicitly, no GPU or comgr is needed.
"""

from __future__ import annotations

import dataclasses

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
    "d128-single-seq-interleave-fp16": _problem(dtype="fp16"),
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
    "d128-decode-block16": _decode(),
    "d256-decode-block16": _decode(head_size=256, num_query_heads=16, num_kv_heads=2),
}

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


def test_head_size_128_follows_the_resolved_body():
    """At head size 128 the knob is exactly the measured bodies: the interleave body
    at block size 16 / 64 (fp16 only without a window), and register-P at block
    size 64 for one-token queries."""
    for block_size in (16, 32, 64):
        for seqlen in (1, 128, 512, 4096):
            for num_seqs in (1, 2, 64):
                for dtype in ("bf16", "fp16"):
                    problem = _problem(
                        block_size=block_size,
                        num_seqs=num_seqs,
                        total_q=seqlen * num_seqs,
                        max_seqlen_q=seqlen,
                        max_seqlen_k=max(seqlen, 2048),
                        dtype=dtype,
                    )
                    interleave = au._enable_softmax_mfma_interleave(problem, "gfx950")
                    register_p = (
                        dtype == "bf16"
                        and seqlen == 1
                        and block_size == 64
                        and au._enable_register_pv(problem, "gfx950")
                    )
                    assert au._enable_2d_exp2_fast(problem, "gfx950") is (
                        (interleave and block_size in (16, 64)) or register_p
                    ), (block_size, seqlen, num_seqs, dtype)


def test_knob_on_and_off_resolve_to_different_names_and_cache_keys(monkeypatch):
    """The dispatcher's resolved decision is part of the tiled cache key: a launcher
    cached for the knob-off kernel must not serve the knob-on request."""
    problem = _ON["d128-single-seq-interleave-bf16"]
    on_key = au._tiled_cache_key(problem, "gfx950")
    on_spec = au._tiled_spec_from_problem(problem, "gfx950")

    monkeypatch.setattr(au, "_enable_2d_exp2_fast", lambda *_: False)
    monkeypatch.setattr(asb, "_enable_2d_exp2_fast", lambda *_: False)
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
