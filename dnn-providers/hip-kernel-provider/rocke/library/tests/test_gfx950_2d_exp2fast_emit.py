# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""CPU-only emit and identity tests for the gfx950 tiled 2D ``use_exp2_fast`` knob.

With the knob on, every exponential of the online softmax (P on each score layout
and alpha) lowers to ``math.exp2_fast`` instead of the guarded ``math.exp2``; the
softcap helper's own pair stays guarded. With it off nothing changes. The knob is
part of the kernel name and of the dispatcher identity, so a knob-on and a knob-off
comparison cannot alias one compiled kernel. Arch is pinned, so no GPU or comgr is
needed.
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
from kernels.gfx950.attention_tiled_2d import (
    UnifiedAttention2DTiledSpec,
    build_unified_attention_2d_tiled,
)
from kernels.gfx950.attention_tiled_2d_fastkv_regp import (
    build_unified_attention_2d_fastkv_register_p,
    make_fastkv_register_p_spec,
    supports_fastkv_register_p_2d_spec,
)
from rocke.core.ir_print import print_ir

# The score layouts the softmax has: 16x16 MFMA, non-transposed 32x32, transposed
# 32x32 (plain, and with the grouped-KV2 softmax). Each is a set of spec overrides
# on the factory spec of a problem.
_NARROW_16 = dict(
    block_m_per_warp=16,
    use_mfma_32x32=False,
    use_transposed_qk_32x32=False,
    use_transposed_scalar_state=False,
    use_transposed_mask_once=False,
    use_transposed_half_local_pv=False,
    use_mfma32_skip_legacy_qreg=False,
    use_transposed_mask_limit=False,
    use_softmax_mfma_interleave=False,
)
_WIDE_32 = {
    k: v
    for k, v in _NARROW_16.items()
    if k not in ("block_m_per_warp", "use_mfma_32x32")
}
_GROUPED_KV2 = dict(
    _WIDE_32, use_transposed_qk_32x32=True, use_grouped_kv2_softmax=True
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
    )
    fields.update(kw)
    return au.UnifiedAttentionProblem(**fields)


_NARROW_PROBLEM = dict(num_query_heads=8, num_kv_heads=8, head_size=64)

# (id, problem fields, spec overrides, number of guarded softcap exponentials)
_CASES = [
    # The production factory specs: the D128 transposed combo (with the
    # interleave), multi-sequence, the D64 combo, and the D256 mask-phase-split spec.
    pytest.param(_problem(), {}, False, id="d128-factory"),
    pytest.param(
        _problem(num_seqs=4, max_seqlen_q=1024, max_seqlen_k=1024),
        {},
        False,
        id="d128-multi-seq",
    ),
    pytest.param(
        _problem(head_size=64, block_size=32, num_query_heads=64),
        {},
        False,
        id="d64-combo",
    ),
    pytest.param(
        _problem(head_size=256, block_size=64), {}, False, id="d256-mask-phase-split"
    ),
    # Every score layout.
    pytest.param(_problem(**_NARROW_PROBLEM), _NARROW_16, False, id="16x16"),
    pytest.param(_problem(), _WIDE_32, False, id="wide-32x32"),
    pytest.param(_problem(), _GROUPED_KV2, False, id="transposed-grouped-kv2"),
    # Every feature the softmax carries into the score before the max.
    pytest.param(_problem(use_sinks=True), {}, False, id="sinks"),
    pytest.param(_problem(use_alibi=True), {}, False, id="alibi"),
    pytest.param(_problem(use_qq_bias=True), {}, False, id="qq-bias"),
    pytest.param(_problem(use_additive_bias=True), {}, False, id="additive-bias"),
    pytest.param(_problem(sliding_window=1024), {}, False, id="sliding-window"),
    pytest.param(_problem(emit_lse=True), {}, False, id="emit-lse"),
    pytest.param(
        _problem(use_alibi=True, **_NARROW_PROBLEM), _NARROW_16, False, id="16x16-alibi"
    ),
    pytest.param(_problem(use_sinks=True), _WIDE_32, False, id="wide-32x32-sinks"),
    # Softcap runs its own exponential pair in the helper; the knob leaves it alone.
    pytest.param(_problem(softcap=30.0), {}, True, id="softcap"),
    pytest.param(
        _problem(softcap=30.0, **_NARROW_PROBLEM), _NARROW_16, True, id="16x16-softcap"
    ),
]


@pytest.fixture(autouse=True)
def _pin_arch(monkeypatch):
    monkeypatch.setattr(au, "_RESOLVED_ATTENTION_ARCH", "gfx950")


def _exp_counts(ir_kernel) -> tuple[int, int]:
    """(``math.exp2_fast``, guarded ``math.exp2``) occurrences in the kernel's IR."""
    ir = print_ir(ir_kernel)
    return (
        len(re.findall(r"math\.exp2_fast\b", ir)),
        len(re.findall(r"math\.exp2(?!_fast)", ir)),
    )


def _spec(problem, overrides, **extra):
    """The factory spec with the knob forced off (the selection layer may turn it
    on for a cohort; these tests pin the emitter, so they pick the arm)."""
    return au._tiled_spec_from_problem(
        problem, "gfx950", overrides={"use_exp2_fast": False, **overrides, **extra}
    )


@pytest.mark.parametrize("problem, overrides, softcap", _CASES)
def test_knob_swaps_every_softmax_exponential(problem, overrides, softcap):
    off = _spec(problem, overrides)
    on = dataclasses.replace(off, use_exp2_fast=True)
    assert off.use_exp2_fast is False
    off_fast, off_guarded = _exp_counts(
        build_unified_attention_2d_tiled(off, arch="gfx950")
    )
    on_fast, on_guarded = _exp_counts(
        build_unified_attention_2d_tiled(on, arch="gfx950")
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


def test_fastkv_register_p_refuses_the_knob():
    """The fastKV register-P wrapper is built natively through the shared narrow
    driver, which has no single-instruction exponential, so both engines refuse the
    knob there (the pack-time predicate agrees); knob off still builds."""
    spec = make_fastkv_register_p_spec(
        _spec(_problem(head_size=64, block_size=32, num_query_heads=64), {})
    )
    on = dataclasses.replace(spec, use_exp2_fast=True)
    off_fast, off_guarded = _exp_counts(
        build_unified_attention_2d_fastkv_register_p(spec, arch="gfx950")
    )
    assert off_fast == 0 and off_guarded > 0
    with pytest.raises(ValueError, match="does not support use_exp2_fast"):
        build_unified_attention_2d_fastkv_register_p(on, arch="gfx950")
    ok, why = supports_fastkv_register_p_2d_spec(on)
    assert not ok and "does not support use_exp2_fast" in why
    assert supports_fastkv_register_p_2d_spec(spec) == (True, "supported")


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
    arch="gfx950",
    mask_type=2,  # BOTTOM_RIGHT_CAUSAL
    dtype="bf16",
)
# A narrow-body and a transposed-body tuning variant of the gfx950 tiled 2D kernel,
# with the config_key and spec_hash develop computed for them before the knob
# existed: a knob left off must keep both, or every stored pin stops resolving.
_STORED = {
    "gfx950_u2d_narrow_nw1_mw16_t1xb_llvm": (
        "71b379b26143236e",
        "c97e33ec12b3b1a4",
    ),
    "gfx950_u2d_transposed32_nw2_mw32_t2xb_llvm": (
        "3473a28ed1ffbef6",
        "947b400a21efa211",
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
