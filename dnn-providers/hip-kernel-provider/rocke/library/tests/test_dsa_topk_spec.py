# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host-level contract tests for DSA top-k: the spec validator and the oracle.

Level 1 (host unit and contract) per TESTING.md 5.0.3, so these run on CPU with
no GPU, no comgr and no lowering. They pin three things the later stages build
on:

* the validator's refusals, especially the ``seqlen_k <= k`` dense-fallback
  boundary, which a benchmark or a numeric test that forgot it would silently
  turn into a measurement of the wrong path;
* the order-preserving f32-to-uint32 key the radix passes consume, including
  the negative-zero normalisation that keeps equal scores producing equal keys;
* the oracle's own semantics (causal bound, ascending output, short-row count,
  sentinel fill, tie-break), because every later gate is stated against it, so
  an oracle that is wrong here is a gate that proves nothing later.
"""

from __future__ import annotations

import numpy as np
import pytest

from builders.common.dsa.hostpack import (
    TOPK_SENTINEL,
    f32_to_sortable_u32,
    ref_topk_select,
)
from kernels.common.dsa_topk import (
    TOPK_KEY_BITS,
    TopkSpec,
    TopkTileSpec,
    dsa_topk_grid,
    dsa_topk_signature,
    is_valid_spec,
)

_ARCHES = ("gfx942", "gfx950")


def _spec(**over) -> TopkSpec:
    """A valid baseline spec, with any field (including tile knobs) overridden."""
    tile = TopkTileSpec(
        block_size=over.pop("block_size", 256),
        bits_per_pass=over.pop("bits_per_pass", 8),
    )
    fields = dict(seqlen_q=8, seqlen_k=1024, k=256, tile=tile)
    fields.update(over)
    return TopkSpec(**fields)


# --------------------------------------------------------------------------
# Spec and validator
# --------------------------------------------------------------------------


@pytest.mark.parametrize("arch", _ARCHES)
def test_default_spec_is_valid(arch: str) -> None:
    ok, why = is_valid_spec(_spec(), arch=arch)
    assert ok, why


def test_unsupported_arch_is_refused() -> None:
    ok, why = is_valid_spec(_spec(), arch="gfx1151")
    assert not ok
    assert "gfx942/gfx950" in why


def test_dense_fallback_boundary_is_refused() -> None:
    """seqlen_k <= k is the dense-fallback shape and must not reach this kernel."""
    for seqlen_k, k in ((256, 256), (128, 256)):
        ok, why = is_valid_spec(_spec(seqlen_k=seqlen_k, k=k))
        assert not ok, f"seqlen_k={seqlen_k} k={k} should refuse"
        assert "dense fallback" in why
    # One above the boundary is a real selection problem.
    ok, why = is_valid_spec(_spec(seqlen_k=257, k=256))
    assert ok, why


@pytest.mark.parametrize(
    "over,needle",
    [
        (dict(k=0), "k must be positive"),
        (dict(seqlen_q=0), "must be positive"),
        (dict(dtype="bf16"), "unsupported score dtype"),
        (dict(block_size=100), "not a multiple of wave_size"),
        (dict(block_size=2048), "outside (0, 1024]"),
        (dict(bits_per_pass=7), f"must divide {TOPK_KEY_BITS}"),
        # Divides 32 and would lower, but nothing builds or runs it, so the
        # validator must not hand dispatch a tile no gate has seen.
        (dict(bits_per_pass=2), "NOT_YET_IMPLEMENTED: bits_per_pass 2"),
        # A multiple of wave_size but not in the built set: it clears the wave
        # check and used to be admitted.
        (dict(block_size=192), "NOT_YET_IMPLEMENTED: block_size 192"),
        # A power of two and a wave multiple, so the old gate let it through,
        # but no golden records it and no GPU case runs it.
        (dict(block_size=512), "NOT_YET_IMPLEMENTED: block_size 512"),
    ],
)
def test_validator_refusals(over: dict, needle: str) -> None:
    ok, why = is_valid_spec(_spec(**over))
    assert not ok
    assert needle in why


def test_bins_may_not_exceed_block_size() -> None:
    """The bin scan is single-block, so num_bins > block_size has no primitive."""
    ok, why = is_valid_spec(_spec(block_size=64, bits_per_pass=8))
    assert not ok
    assert "single-block" in why
    # Same digit width fits once the block is wide enough.
    ok, _ = is_valid_spec(_spec(block_size=256, bits_per_pass=8))
    assert ok


def test_i32_offset_overflow_is_refused() -> None:
    ok, why = is_valid_spec(_spec(seqlen_q=2**20, seqlen_k=2**12, k=2048))
    assert not ok
    assert "overflows the i32" in why


def test_runtime_shape_is_not_in_the_kernel_name() -> None:
    """One binary per (block_size, bits_per_pass) serves every shape and every k."""
    a = _spec(seqlen_q=8, seqlen_k=1024, k=256).kernel_name()
    b = _spec(seqlen_q=4096, seqlen_k=65536, k=2048).kernel_name()
    assert a == b
    assert _spec(bits_per_pass=4).kernel_name() != a


def test_lds_fits_and_tracks_the_tile() -> None:
    """The budget must charge every buffer the kernel allocates, not most.

    This used to re-derive ``4 * (num_bins + block_size)``, the same expression
    lds_bytes() computed, which is why it did not notice that the 2-slot
    broadcast scratch was allocated but never charged. Counting the three
    buffers by name is the point: a fourth one added without a matching term in
    lds_bytes() fails here.
    """
    from kernels.common.dsa_topk import _LDS_MISC_SLOTS

    spec = _spec()
    hist = spec.tile.num_bins
    scan = spec.tile.block_size
    misc = _LDS_MISC_SLOTS
    assert spec.lds_bytes() == 4 * (hist + scan + misc)
    # The whole point of the counting algorithm: a few KB, not the ~16 KB per
    # query a streaming best-of-k set would hold against the 64 KB cap.
    assert spec.lds_bytes() < 8 * 1024


def test_grid_is_one_workgroup_per_query_row() -> None:
    assert dsa_topk_grid(_spec(seqlen_q=37)) == (37, 1, 1)


def test_signature_carries_runtime_shape_and_k() -> None:
    sig = dsa_topk_signature(_spec())
    assert [p["name"] for p in sig] == [
        "scores",
        "topk_idx",
        "topk_count",
        "q_pos_base",
        "seqlen_q",
        "seqlen_k",
        "k",
    ]
    by_name = {p["name"]: p["type"] for p in sig}
    assert by_name["scores"] == "ptr<f32, global>"
    assert by_name["topk_idx"] == "ptr<i32, global>"
    assert by_name["topk_count"] == "ptr<i32, global>"
    # seqlen_q, seqlen_k and k ride in as scalars, which is what lets one binary
    # serve every shape and every k.
    for scalar in ("q_pos_base", "seqlen_q", "seqlen_k", "k"):
        assert by_name[scalar] == "i32", (scalar, by_name[scalar])


# --------------------------------------------------------------------------
# Launch-time gates
#
# These bound the three runtime kernel arguments and the causal base, the only
# inputs a launch can breach after the binary exists. They had no tests at all
# while the indexer's equivalents did, which is how the causal ceiling shipped
# one too loose: the arithmetic was transcribed from a kernel that adds no
# "+ 1", and nothing asserted the boundary either side.
# --------------------------------------------------------------------------


def test_causal_base_ceiling_is_tight_against_the_count_not_the_position() -> None:
    """``hi`` must bound ``q_pos_base + seqlen_q``, one tighter than the position.

    The kernel's candidate count is ``q_pos_base + q + 1``. A ceiling computed
    for ``q_pos_base + q`` lets the last row's count reach 2**31 and wrap. Both
    sides of the boundary are pinned, because an off-by-one that only moves the
    ceiling by one is invisible to a test that checks a single value.
    """
    from kernels.common.dsa_topk import validate_causal_base

    seqlen_q = 8
    hi = (2**31 - 1) - seqlen_q
    ok, _ = validate_causal_base(hi, seqlen_q)
    assert ok, "the largest base whose count still fits must be admitted"
    ok, why = validate_causal_base(hi + 1, seqlen_q)
    assert not ok, "one past the ceiling makes the last row's count wrap"
    assert "q_pos_base" in why
    # The looser ceiling this used to carry, inherited from the indexer, whose
    # kernel adds no "+ 1". It must now be refused.
    assert not validate_causal_base((2**31 - 1) - (seqlen_q - 1), seqlen_q)[0]


def test_a_negative_causal_base_is_refused_unless_a_test_asks_for_it() -> None:
    from kernels.common.dsa_topk import validate_causal_base

    ok, why = validate_causal_base(-1, 8)
    assert not ok
    assert "out of range" in why
    # The device clamps it, and the escape exists so the clamp's own GPU test
    # can reach the device. The ceiling still applies through the escape.
    assert validate_causal_base(-4096, 8, allow_negative=True)[0]
    assert not validate_causal_base(2**31 - 1, 8, allow_negative=True)[0]


@pytest.mark.parametrize(
    "dims,needle",
    [
        # The score read index is q*seqlen_k + s, computed in i32 on device.
        ((2**20, 2**11, 64), "score-matrix offset"),
        ((256, 256, 256), "dense fallback"),
        ((0, 1024, 64), "must be positive"),
        ((8, 1024, 0), "k must be positive"),
    ],
)
def test_runtime_dim_gates_refuse_a_launch_shape(dims, needle) -> None:
    """``--shape`` can replace the shape the spec was validated against."""
    from kernels.common.dsa_topk import validate_runtime_dims

    ok, why = validate_runtime_dims(*dims)
    assert not ok, f"{dims} should be refused"
    assert needle in why, why


def test_the_topk_idx_offset_gate_is_unreachable_while_sk_exceeds_k() -> None:
    """Dead today, kept on purpose, and pinned so the reason is not lost.

    ``seqlen_q*k`` cannot overflow before ``seqlen_q*seqlen_k`` does, because
    ``seqlen_k > k`` is refused earlier, so the score-matrix gate always fires
    first. The branch is retained because that dominance is a consequence of
    the dense-fallback refusal, not of the ABI: review has already proposed
    moving that refusal out to dispatch, and the day it moves this gate becomes
    the only thing standing between a wide-k launch and a wrapped write offset.

    If this test starts failing, the ordering changed and the gate is live
    again. Do not delete it then.
    """
    from kernels.common.dsa_topk import validate_runtime_dims

    # Every shape that overflows the output offset overflows the score offset
    # too, so the message names the score matrix.
    ok, why = validate_runtime_dims(2**20, 2**11 + 1, 2**11)
    assert not ok
    assert "score-matrix offset" in why, why


def test_the_manifest_raises_rather_than_returning_a_reason() -> None:
    """The two call styles must stay in step: the kernel returns, the manifest
    raises. A launch path that silently ignored a returned reason would be the
    same hole these gates exist to close."""
    from builders.common.dsa.topk_manifest import (
        _validate_offsets,
        _validate_q_pos_base,
    )

    with pytest.raises(ValueError, match="dense fallback"):
        _validate_offsets(8, 256, 256)
    with pytest.raises(ValueError, match="q_pos_base"):
        _validate_q_pos_base(-1, 8)
    with pytest.raises(ValueError, match="q_pos_base"):
        _validate_q_pos_base((2**31 - 1) - 7, 8)


# --------------------------------------------------------------------------
# The order-preserving key
# --------------------------------------------------------------------------


def test_key_mapping_is_order_preserving() -> None:
    vals = np.array(
        [-3.0e38, -1e10, -1.5, -1.0, -1e-30, 0.0, 1e-30, 1.0, 1.5, 1e10, 3.0e38],
        dtype=np.float32,
    )
    keys = f32_to_sortable_u32(vals)
    assert np.all(np.diff(keys.astype(np.int64)) > 0), keys


def test_key_mapping_normalises_negative_zero() -> None:
    """-0.0 and +0.0 are numerically equal, so they must map to the same key."""
    keys = f32_to_sortable_u32(np.array([-0.0, 0.0], dtype=np.float32))
    assert keys[0] == keys[1]


def test_a_positive_nan_is_caught_by_the_exact_match_gate() -> None:
    """NaN is out of contract, and a positive one makes the two sides differ.

    The key ranks a positive NaN above every real score (it is the kernel's own
    mapping), while the oracle sorts on the floats, where numpy puts NaN last.
    That disagreement is what makes a positive NaN reaching this stage fail the
    exact-match gate instead of passing silently. See the companion test below
    for the half this does not cover.
    """
    keys = f32_to_sortable_u32(np.array([np.nan, 3.4e38, -3.4e38], dtype=np.float32))
    assert keys[0] > keys[1] > keys[2], keys

    scores = np.array([[1.0, np.nan, 3.0, 2.0]], dtype=np.float32)
    idx, cnt = ref_topk_select(scores, 2, q_pos_base=4)
    assert cnt[0] == 2
    # The oracle takes 3.0 and 2.0 and leaves the NaN; the kernel's key would
    # have taken the NaN first.
    assert np.array_equal(idx[0], np.array([2, 3], dtype=np.int32))


def test_a_negative_nan_slips_through_the_exact_match_gate() -> None:
    """The known blind spot, pinned so nobody claims this stage detects NaN.

    A negative NaN takes the key mapping's sign-bit-set branch, so every bit is
    inverted and it ranks *below* every real score. The oracle ranks any NaN
    last as well. The two therefore agree, the gate passes, and the row quietly
    drops a key it should have weighed. Scores being finite is the caller's
    contract to keep, not something this kernel enforces.

    This test documents the gap rather than closing it. Closing it would mean an
    ``fcmp uno`` per score in the innermost loop, which the f32 numerics doc
    reserves for a kernel that must keep or reject NaN by contract. If that
    changes, this test is the one to invert.
    """
    keys = f32_to_sortable_u32(
        np.array([np.nan, 3.4e38, -3.4e38, -np.nan], dtype=np.float32)
    )
    # Positive NaN ranks highest, negative NaN ranks lowest, both outside the
    # range of any real score.
    assert keys[0] > keys[1] > keys[2] > keys[3], keys

    scores = np.array([[1.0, -np.nan, 3.0, 2.0]], dtype=np.float32)
    idx, cnt = ref_topk_select(scores, 2, q_pos_base=4)
    # Same answer the kernel's key order gives, which is why it is silent.
    assert cnt[0] == 2
    assert np.array_equal(idx[0], np.array([2, 3], dtype=np.int32))


def test_oracle_floors_a_bound_before_the_sequence_start() -> None:
    """A negative ``q_pos_base`` leaves a row with no candidates, not a negative
    count. The kernel floors the same way, so ``topk_count`` can never be read
    downstream as a negative gather length."""
    scores = np.zeros((3, 16), dtype=np.float32)
    idx, cnt = ref_topk_select(scores, 4, q_pos_base=-8)
    assert np.all(cnt == 0)
    assert np.all(idx == TOPK_SENTINEL)


def test_key_mapping_matches_a_sort_on_random_data() -> None:
    rng = np.random.default_rng(0)
    vals = rng.standard_normal(4096).astype(np.float32) * 1e3
    by_float = np.argsort(vals, kind="stable")
    by_key = np.argsort(f32_to_sortable_u32(vals), kind="stable")
    assert np.array_equal(by_float, by_key)


# --------------------------------------------------------------------------
# The oracle
# --------------------------------------------------------------------------


def test_oracle_matches_argsort_without_causal_masking() -> None:
    rng = np.random.default_rng(1)
    seqlen_q, seqlen_k, k = 4, 512, 64
    scores = rng.standard_normal((seqlen_q, seqlen_k)).astype(np.float32)
    # q_pos_base past the key length makes every key visible to every row.
    idx, cnt = ref_topk_select(scores, k, q_pos_base=seqlen_k)
    assert np.all(cnt == k)
    for q in range(seqlen_q):
        expect = np.sort(np.argsort(-scores[q], kind="stable")[:k])
        assert np.array_equal(idx[q], expect.astype(np.int32))


def test_oracle_output_is_sorted_ascending() -> None:
    rng = np.random.default_rng(2)
    scores = rng.standard_normal((6, 256)).astype(np.float32)
    idx, cnt = ref_topk_select(scores, 32, q_pos_base=256)
    for q in range(idx.shape[0]):
        real = idx[q, : cnt[q]]
        assert np.all(np.diff(real) > 0), real


def test_oracle_respects_the_causal_bound() -> None:
    """Row t may only select keys at or before position q_pos_base + t."""
    rng = np.random.default_rng(3)
    seqlen_q, seqlen_k, k = 8, 64, 4
    scores = rng.standard_normal((seqlen_q, seqlen_k)).astype(np.float32)
    idx, cnt = ref_topk_select(scores, k, q_pos_base=0)
    for q in range(seqlen_q):
        assert np.all(idx[q, : cnt[q]] <= q)


def test_oracle_short_rows_report_a_short_count_and_sentinel_fill() -> None:
    """Early rows have fewer than k valid keys, so they select all of them."""
    rng = np.random.default_rng(4)
    k = 8
    scores = rng.standard_normal((6, 64)).astype(np.float32)
    idx, cnt = ref_topk_select(scores, k, q_pos_base=0)
    for q in range(6):
        visible = min(k, q + 1)
        assert cnt[q] == visible
        # Everything visible is selected, in order.
        expect = np.arange(visible, dtype=np.int32)
        assert np.array_equal(idx[q, : cnt[q]], expect)
        assert np.all(idx[q, cnt[q] :] == TOPK_SENTINEL)


def test_oracle_breaks_ties_toward_the_lower_position() -> None:
    """All-equal scores: the selection is the first k positions, in order."""
    scores = np.zeros((1, 32), dtype=np.float32)
    idx, cnt = ref_topk_select(scores, 5, q_pos_base=32)
    assert cnt[0] == 5
    assert np.array_equal(idx[0], np.arange(5, dtype=np.int32))


def test_oracle_tie_at_the_boundary_admits_the_earlier_key() -> None:
    """Two keys tie exactly at the k-th slot; the earlier position wins."""
    scores = np.array([[5.0, 1.0, 3.0, 1.0]], dtype=np.float32)
    idx, cnt = ref_topk_select(scores, 3, q_pos_base=4)
    assert cnt[0] == 3
    # 5.0 at 0 and 3.0 at 2 are unambiguous; the 1.0 tie picks position 1.
    assert np.array_equal(idx[0], np.array([0, 1, 2], dtype=np.int32))


def test_oracle_never_selects_a_masked_future_key() -> None:
    """A sentinel-scored key is ranked last even though the bound already hides it."""
    from builders.common.dsa.hostpack import NEG_INF_SCORE

    scores = np.full((1, 8), NEG_INF_SCORE, dtype=np.float32)
    scores[0, 3] = 1.0
    scores[0, 6] = 2.0
    idx, cnt = ref_topk_select(scores, 2, q_pos_base=8)
    assert cnt[0] == 2
    assert np.array_equal(idx[0], np.array([3, 6], dtype=np.int32))
