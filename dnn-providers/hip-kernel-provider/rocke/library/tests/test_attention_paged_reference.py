# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host pieces of the torch-free paged attention numeric tests.

The host encoding accepts only fp16 and bf16, so a test written for another
dtype fails loudly instead of having its values read as bf16. A random cache
drawn a few blocks at a time holds the bits of one draw of its whole shape.
The ALiBi and QQ-bias helpers turn the kernels' bias inputs into additive
score biases, and the paged reference applies them on the gathered keys.

No GPU required.
"""

from __future__ import annotations

import numpy as np
import pytest
from rocke.numeric.sdpa_reference import sdpa_reference

from ._attention_paged_reference import (
    RANDOM_HALF_CACHE_BLOCKS_PER_DRAW,
    alibi_score_bias,
    decode_half,
    encode_half,
    paged_attention_reference,
    qq_score_bias,
    random_half_cache,
    round_to_half,
    rows_with_keys,
)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_half_dtypes_round_trip_exact_values(dtype):
    values = np.array([0.0, 1.0, -2.5, 0.125], dtype=np.float32)
    np.testing.assert_array_equal(round_to_half(values, dtype), values)


@pytest.mark.parametrize("helper", [encode_half, decode_half, round_to_half])
@pytest.mark.parametrize("dtype", ["fp8e4m3", "fp32", "float16", ""])
def test_non_half_dtype_is_refused(helper, dtype):
    values = np.zeros(4, dtype=np.float32)
    with pytest.raises(
        ValueError, match=rf"dtype={dtype!r}, expected one of \('fp16', 'bf16'\)"
    ):
        helper(values, dtype)


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_a_random_cache_drawn_in_pieces_is_one_draw_of_the_whole_shape(dtype):
    """The cache holds the bits of one float32 draw of the whole shape, rounded
    to the dtype, though it is drawn a few blocks at a time: two whole draws and
    part of a third here."""
    shape = (2 * RANDOM_HALF_CACHE_BLOCKS_PER_DRAW + 3, 2, 1, 4)
    drawn = random_half_cache(np.random.default_rng(7), shape, dtype)
    whole = np.random.default_rng(7).standard_normal(shape, dtype=np.float32)
    expected = encode_half(round_to_half(whole, dtype), dtype)
    assert drawn.dtype == expected.dtype
    np.testing.assert_array_equal(drawn.view(np.uint16), expected.view(np.uint16))


@pytest.mark.parametrize("num_blocks", [0, 3])
def test_a_random_cache_of_a_non_half_dtype_is_refused(num_blocks):
    with pytest.raises(
        ValueError, match=r"dtype='fp32', expected one of \('fp16', 'bf16'\)"
    ):
        random_half_cache(np.random.default_rng(7), (num_blocks, 2, 1, 4), "fp32")


def test_alibi_bias_counts_keys_from_the_bottom_right_offset():
    # q_len 2, kv_len 5: context_len 3, so key k gets slope * (k - 3).
    bias = alibi_score_bias([0.5, -1.0], q_len=2, kv_len=5)
    assert bias.shape == (2, 2, 5)
    np.testing.assert_array_equal(bias[0, 1], [-1.5, -1.0, -0.5, 0.0, 0.5])
    np.testing.assert_array_equal(bias[1, 0], [3.0, 2.0, 1.0, 0.0, -1.0])
    np.testing.assert_array_equal(bias[:, 0], bias[:, 1])


def test_qq_bias_reads_the_query_window_and_is_zero_outside():
    # q_len 2, kv_len 4: context_len 2; keys 2 and 3 read columns 0 and 1, and
    # a row stride of 1 leaves key 3 out of range.
    qq = np.array([[10.0], [20.0]])
    np.testing.assert_array_equal(
        qq_score_bias(qq, q_len=2, kv_len=4), [[0, 0, 10, 0], [0, 0, 20, 0]]
    )


def test_paged_reference_applies_softcap_bias_and_sinks_on_the_gathered_keys():
    """Paged through a shuffled block table, the result equals a direct
    computation over the contiguous keys."""
    rng = np.random.default_rng(0)
    q_len, kv_len, block_size, heads, head_size = 3, 6, 4, 2, 8
    q = rng.standard_normal((q_len, heads, head_size))
    keys = rng.standard_normal((kv_len, heads, head_size))
    values = rng.standard_normal((kv_len, heads, head_size))
    block_ids = np.array([2, 0])
    k_cache = np.zeros((3, block_size, heads, head_size))
    v_cache = np.zeros_like(k_cache)
    for page, block in enumerate(block_ids):
        tokens = slice(page * block_size, min((page + 1) * block_size, kv_len))
        k_cache[block, : tokens.stop - tokens.start] = keys[tokens]
        v_cache[block, : tokens.stop - tokens.start] = values[tokens]
    bias = alibi_score_bias([0.25, 0.5], q_len, kv_len)
    sinks = np.array([0.5, -1.0])
    softcap, scale = 2.0, 0.3

    got = paged_attention_reference(
        q,
        k_cache,
        v_cache,
        kv_len,
        block_ids,
        scale,
        score_bias=bias,
        softcap=softcap,
        sinks=sinks,
    )

    want = np.zeros_like(got)
    for head in range(heads):
        scores = softcap * np.tanh(scale * q[:, head] @ keys[:, head].T / softcap)
        scores = scores + bias[head]
        visible = np.arange(kv_len)[None, :] <= np.arange(q_len)[:, None] + 3
        scores = np.where(visible, scores, -np.inf)
        weights = np.exp(scores)
        weights /= weights.sum(-1, keepdims=True) + np.exp(sinks[head])
        want[:, head] = weights @ values[:, head]
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("top_left", [False, True])
@pytest.mark.parametrize("sliding_window", [0, 1, 3, 40])
@pytest.mark.parametrize(("q_len", "kv_len"), [(8, 8), (8, 3), (3, 8), (16, 5)])
def test_rows_with_keys_matches_the_oracle_lse(q_len, kv_len, sliding_window, top_left):
    rng = np.random.default_rng(0)
    q = rng.standard_normal((q_len, 2, 4))
    kv = rng.standard_normal((kv_len, 1, 4))
    _out, lse = sdpa_reference(
        q,
        kv,
        kv,
        scale=0.5,
        left_bound=sliding_window - 1 if sliding_window > 0 else None,
        right_bound=0,
        top_left=top_left,
        q_offsets=[0, q_len],
        kv_offsets=[0, kv_len],
    )
    expected = np.isfinite(lse).any(axis=-1)
    got = rows_with_keys(
        q_len, kv_len, sliding_window=sliding_window, top_left=top_left
    )
    np.testing.assert_array_equal(got, expected)
