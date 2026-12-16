# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only emit and identity tests for the gfx942 tiled 2D ``use_exp2_fast`` knob.

With the knob on, every exponential of the online softmax (P on each score layout
and alpha) lowers to ``math.exp2_fast`` instead of the guarded ``math.exp2``; the
softcap helper's own pair stays guarded. With it off nothing changes. The knob is
part of the kernel name and of the dispatcher identity, so a knob-on and a knob-off
comparison cannot alias one compiled kernel. The 4-wave GQA builder shares the
spec's kernel name but picks its own exponential, so no 4-wave route may resolve
the knob. Arch is pinned, so no GPU or comgr is needed.
"""

from __future__ import annotations

import dataclasses
import re

import kernels.common.attention_unified as au
import pytest
from dispatch.attention import (
    AttentionRequest,
    dispatch_attention,
    tuning_spec_with_knobs,
)
from kernels.gfx942.attention_tiled_2d import (
    UnifiedAttention2DTiledSpec,
    build_unified_attention_2d_tiled,
    supports_tiled_2d_spec,
)
from rocke.core.ir_print import print_ir

# The non-transposed 32x32x8 score layout, as a set of spec overrides on the
# factory spec of the bf16 head-size-128 flash problem (parity config 15).
_WIDE_32 = dict(
    use_transposed_qk_32x32=False,
    use_transposed_scalar_state=False,
    use_transposed_invariant_hoist=False,
    use_transposed_mask_once=False,
    use_transposed_mask_limit=False,
    use_conflict_free_v_store=False,
    use_k_single_buffer=False,
    use_k_sliced_ring=False,
)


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
        num_cus=304,
        num_kv_blocks=4096 // 16 + 8,
    )
    fields.update(kw)
    return au.UnifiedAttentionProblem(**fields)


def _decode(**kw):
    """One-token decode of 8 sequences with 512 cached keys."""
    block = kw.get("block_size", 64)
    fields = dict(
        total_q=8,
        num_seqs=8,
        max_seqlen_q=1,
        max_seqlen_k=512,
        block_size=block,
        num_kv_blocks=8 * (512 // block) + 8,
    )
    fields.update(kw)
    return _problem(**fields)


# Problems whose resolved gfx942 body is each layout the knob reaches: the wide
# transposed bodies (K/V ring on fp16 and bf16, bf16 without a ring), the narrow
# and register-P bodies, and the narrow num_warps=4 window body.
_FLASH_FP16_RING = dict(dtype="fp16")
_FLASH_BF16_WIDE = {}
_FLASH_BF16_RING = dict(head_size=64, block_size=32, num_query_heads=64)
_NARROW_FP16 = dict(
    dtype="fp16",
    total_q=512,
    max_seqlen_q=512,
    max_seqlen_k=512,
    block_size=64,
    num_kv_blocks=512 // 64 + 8,
)
_REGISTER_P_BF16 = dict(
    total_q=512,
    max_seqlen_q=512,
    max_seqlen_k=512,
    block_size=64,
    num_kv_blocks=512 // 64 + 8,
)
_NARROW_NW4_WINDOW = dict(
    head_size=64,
    num_query_heads=64,
    total_q=2048,
    max_seqlen_q=2048,
    max_seqlen_k=2048,
    num_kv_blocks=2048 // 16 + 8,
    sliding_window=128,
    use_sinks=True,
)

# (problem, spec overrides, softcap)
_CASES = [
    pytest.param(_problem(**_FLASH_FP16_RING), {}, False, id="fp16-d128-flash-ring"),
    pytest.param(_problem(**_FLASH_BF16_WIDE), {}, False, id="bf16-d128-flash-wide"),
    pytest.param(_problem(**_FLASH_BF16_RING), {}, False, id="bf16-d64-flash-ring"),
    pytest.param(_problem(**_NARROW_FP16), {}, False, id="fp16-d128-narrow"),
    pytest.param(_problem(**_REGISTER_P_BF16), {}, False, id="bf16-d128-register-p"),
    pytest.param(
        _problem(**_NARROW_NW4_WINDOW), {}, False, id="bf16-d64-narrow-nw4-window"
    ),
    pytest.param(
        _decode(dtype="fp16", head_size=64, num_query_heads=64),
        {},
        False,
        id="fp16-d64-decode",
    ),
    pytest.param(_problem(), _WIDE_32, False, id="wide-32x32-non-transposed"),
    # Every feature the softmax carries into the score before the max (the factory
    # resolves these to the narrow body).
    pytest.param(_problem(dtype="fp16", use_sinks=True), {}, False, id="sinks"),
    pytest.param(_problem(dtype="fp16", use_alibi=True), {}, False, id="alibi"),
    pytest.param(_problem(dtype="fp16", use_qq_bias=True), {}, False, id="qq-bias"),
    pytest.param(_problem(dtype="fp16", emit_lse=True), {}, False, id="emit-lse"),
    # Softcap runs its own exponential pair in the helper; the knob leaves it alone.
    pytest.param(_problem(dtype="fp16", softcap=30.0), {}, True, id="flash-softcap"),
    pytest.param(_problem(**_NARROW_FP16, softcap=30.0), {}, True, id="narrow-softcap"),
]


@pytest.fixture(autouse=True)
def _pin_arch(monkeypatch):
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", "gfx942")


def _exp_counts(ir_kernel) -> tuple[int, int]:
    """(``math.exp2_fast``, guarded ``math.exp2``) occurrences in the kernel's IR."""
    ir = print_ir(ir_kernel)
    return (
        len(re.findall(r"math\.exp2_fast\b", ir)),
        len(re.findall(r"math\.exp2(?!_fast)", ir)),
    )


def _spec(problem, overrides, **extra):
    """The factory spec with the knob forced off, so the tests pick the arm."""
    return au._tiled_spec_from_problem(
        problem, "gfx942", overrides={"use_exp2_fast": False, **overrides, **extra}
    )


@pytest.mark.parametrize("problem, overrides, softcap", _CASES)
def test_knob_swaps_every_softmax_exponential(problem, overrides, softcap):
    off = _spec(problem, overrides)
    on = dataclasses.replace(off, use_exp2_fast=True)
    assert off.use_exp2_fast is False
    off_fast, off_guarded = _exp_counts(
        build_unified_attention_2d_tiled(off, arch="gfx942")
    )
    on_fast, on_guarded = _exp_counts(
        build_unified_attention_2d_tiled(on, arch="gfx942")
    )
    assert off_fast == 0 and off_guarded > 0
    # Every site moves: none is left behind, none is added.
    assert on_fast + on_guarded == off_guarded
    assert on_fast > 0
    if softcap:
        # The helper's pair (an exponential per sign) is out of scope and stays guarded.
        assert on_guarded > 0 and on_guarded % 2 == 0
    else:
        assert on_guarded == 0


def test_knob_is_a_keyword_only_default_off_bool():
    field = {f.name: f for f in dataclasses.fields(UnifiedAttention2DTiledSpec)}[
        "use_exp2_fast"
    ]
    assert field.default is False and field.kw_only
    spec = _spec(_problem(), {})
    with pytest.raises(ValueError):
        dataclasses.replace(spec, use_exp2_fast="false")


def test_kernel_name_tags_only_the_knob_on_spec():
    off = _spec(_problem(), {})
    on = dataclasses.replace(off, use_exp2_fast=True)
    assert "e2f" not in off.kernel_name().split("_")
    assert on.kernel_name().split("_").count("e2f") == 1
    assert on.kernel_name().replace("_e2f", "") == off.kernel_name()
    # The LSE suffix stays last.
    lse = dataclasses.replace(on, emit_lse=True)
    assert lse.kernel_name().endswith("_e2f_lse")


@pytest.mark.parametrize("problem, overrides, softcap", _CASES)
def test_pack_time_predicate_ignores_the_knob(problem, overrides, softcap):
    """The native pack-time support predicate must not read the knob: a spec that
    packs with the knob off packs with it on."""
    off = _spec(problem, overrides)
    on = dataclasses.replace(off, use_exp2_fast=True)
    assert supports_tiled_2d_spec(on) == supports_tiled_2d_spec(off)


# ---------------------------------------------------------------------------
# 4-wave GQA routes
# ---------------------------------------------------------------------------

_WINDOW_D128 = dict(
    total_q=8192,
    max_seqlen_q=8192,
    max_seqlen_k=8192,
    num_kv_blocks=8192 // 16 + 8,
    sliding_window=4096,
)
_CAUSAL_D256 = dict(
    head_size=256,
    num_query_heads=16,
    num_kv_heads=2,
)


@pytest.mark.parametrize(
    "problem",
    [
        pytest.param(_problem(dtype="bf16", **_WINDOW_D128), id="bf16-d128-window"),
        pytest.param(_problem(dtype="fp16", **_WINDOW_D128), id="fp16-d128-window"),
        pytest.param(_problem(**_CAUSAL_D256), id="bf16-d256-causal"),
    ],
)
def test_4warp_routes_never_take_the_knob(problem):
    """The 4-wave GQA builder names its kernels from this spec and already emits
    the fast exponential, so a knob-on spec there would rename a kernel whose body
    does not change."""
    assert au._gfx942_4warp_fast(problem, "gfx942")
    spec = au._tiled_spec_from_problem(problem, "gfx942")
    assert spec.use_exp2_fast is False


# ---------------------------------------------------------------------------
# Dispatcher identity
# ---------------------------------------------------------------------------

_REQ = AttentionRequest(
    batch=1,
    nhead_q=32,
    nhead_k=8,
    seqlen_q=256,
    seqlen_k=256,
    hdim_q=128,
    hdim_v=128,
    arch="gfx942",
    mask_type=2,  # BOTTOM_RIGHT_CAUSAL
    dtype="bf16",
)
# A narrow-body and a transposed-body tuning variant of the gfx942 tiled 2D kernel,
# with the config_key and spec_hash develop computed for them before the knob
# existed: a knob left off must keep both, or every stored pin stops resolving.
_STORED = {
    "gfx942_u2d_narrow_nw1_mw16_t1xb_llvm": (
        "23742b663ef81a19",
        "738d09721910c8ad",
    ),
    "gfx942_u2d_transposed_x8_nw2_mw32_t4xb_llvm": (
        "7de27360a59d8c9e",
        "c48eb463d5303d03",
    ),
}


def _resolved(spec_id, knobs):
    return dispatch_attention(
        dataclasses.replace(
            _REQ, algorithm="unified_tuning", spec_id=spec_id, tuning_knobs=knobs
        )
    )


@pytest.mark.parametrize("spec_id", _STORED)
def test_knob_splits_kernel_name_cache_key_and_spec_hash(spec_id):
    off = _resolved(spec_id, {})
    on = _resolved(spec_id, {"use_exp2_fast": True})
    assert off.spec.kernel_spec.use_exp2_fast is False
    assert on.spec.kernel_spec.use_exp2_fast is True
    assert on.spec.kernel_name() == off.spec.kernel_name() + "_e2f"
    assert on.spec.cache_key() != off.spec.cache_key()
    assert on.spec.identity() != off.spec.identity()
    assert on.spec.config_key != off.spec.config_key
    assert on.spec.tuning_id != off.spec.tuning_id
    assert on.kernel_id.spec_hash != off.kernel_id.spec_hash
    # The A/B arms differ in this one field alone.
    assert dataclasses.replace(on.spec.kernel_spec, use_exp2_fast=False) == (
        off.spec.kernel_spec
    )


@pytest.mark.parametrize("spec_id", _STORED)
def test_knob_off_keeps_the_stored_identities(spec_id):
    config_key, spec_hash = _STORED[spec_id]
    off = _resolved(spec_id, {})
    assert off.spec.config_key == config_key
    assert off.kernel_id.spec_hash == spec_hash
    # Naming the knob off explicitly is the same configuration.
    explicit = tuning_spec_with_knobs(_REQ, spec_id, {"use_exp2_fast": False})
    assert explicit.config_key == config_key
    assert explicit.tuning_id == off.spec.tuning_id
    on = tuning_spec_with_knobs(_REQ, spec_id, {"use_exp2_fast": True})
    assert on.config_key != config_key


def test_4warp_tuning_candidate_refuses_the_knob():
    """The 4-wave GQA tuning candidate is not tunable: no knob, this one included,
    can rename its kernel."""
    with pytest.raises(Exception, match="not tunable"):
        tuning_spec_with_knobs(
            _REQ,
            "gfx942_u2d_gfx942_4warp_nw1_mw32_t64_llvm",
            {"use_exp2_fast": True},
        )
