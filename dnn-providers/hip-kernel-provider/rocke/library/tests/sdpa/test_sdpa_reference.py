# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""``sdpa_reference_from_request`` against an independent oracle.

The oracle shares none of the vectorised attention math the reference
delegates to: a scalar fp64 loop that transliterates hipDNN's
``CpuFpReferenceSdpa::forward`` (bias indexed the way its ``computeMaskIndex``
does, band from its ``isMasked``, transliterated below as :func:`hipdnn_keep`
rather than shared with the oracle's ``keep``), extended per batch the way
hipDNN's golden generator runs GROUP mode. Its dropout keep bit is a scalar
Philox4x32-10 written from the SdpaSemanticsRegister SEM-015 text, not
``rocke.numeric.philox_dropout``.
"""

from __future__ import annotations

import math
import zlib
from dataclasses import replace

import numpy as np
from rocke.numeric.philox_dropout import philox_keep_mask
import pytest

from dispatch.sdpa import SdpaBias, SdpaFp8, SdpaTensor
from tests.sdpa.helpers import strided_view
from tests.sdpa.request_reference import sdpa_reference_from_request
from tests.sdpa.request_cases import (
    CASES,
    bshd,
    make_request,
    make_tensors,
    packed,
)

NOT_IMPLEMENTED = {
    "alibi": "alibi",
    "paged": "paged",
    "block_mask": "block_mask",
    "sinks": "sinks",
    "fp8_s_o": "fp8_s_o",
    "max_sum_exp": "max_sum_exp",
}


def hipdnn_keep(q, k, s_q, s_kv, diagonal, left_bound, right_bound):
    """hipDNN's ``CpuFpReferenceSdpa`` band (``isMasked``), cuDNN's meaning.

    Keeps ``k`` in ``(q + off - L, q + off + R]``: ``left_bound = L`` keeps the
    ``L`` keys ending at the diagonal. Transliterated, not imported, so the
    oracle's ``L - 1`` conversion is checked against hipDNN's own rule.
    """
    off = 0 if diagonal == "top_left" else s_kv - s_q
    if right_bound >= 0 and k > q + off + right_bound:
        return False
    if left_bound >= 0 and k <= q + off - left_bound:
        return False
    return True


def philox_words(counter, seed):
    """Philox4x32-10 of a 64-bit counter (words lo, hi, 0, 0) under a 64-bit
    seed, as four uint32 Python ints."""
    m = 0xFFFFFFFF
    c = [counter & m, (counter >> 32) & m, 0, 0]
    k0, k1 = seed & m, (seed >> 32) & m
    for _ in range(10):
        p0, p1 = c[0] * 0xD2511F53, c[2] * 0xCD9E8D57
        c = [(p1 >> 32) ^ c[1] ^ k0, p1 & m, (p0 >> 32) ^ c[3] ^ k1, p0 & m]
        k0, k1 = (k0 + 0x9E3779B9) & m, (k1 + 0xBB67AE85) & m
    return c


def philox_keep(b, h, i, j, *, h_q, s_q, s_kv, p, seed, offset):
    """SEM-015's keep bit of element (b, h, i, j): word ``j mod 4`` at counter
    ``offset + ((b Hq + h) Sq + i) ceil(Skv / 4) + floor(j / 4)``, kept iff it
    exceeds ``int32(f32(p - 0.5) 2^32)`` read as int32."""
    counter = offset + ((b * h_q + h) * s_q + i) * -(-s_kv // 4) + j // 4
    word = philox_words(counter & (2**64 - 1), seed & (2**64 - 1))[j % 4]
    signed = word - (1 << 32) if word >= 1 << 31 else word
    threshold = int(np.float32(np.float32(p) - np.float32(0.5)) * np.float32(2**32))
    return signed > threshold


def _lengths(req, tensors, name, ragged_key, extent):
    if getattr(req, name) is not None:
        return np.asarray(tensors[name]).reshape(-1)
    if ragged_key in tensors:
        return np.diff(np.asarray(tensors[ragged_key]).reshape(-1))
    return np.full(req.batch, extent)


def _unpack(req, tensors, name, lengths):
    t = getattr(req, name)
    if not t.ragged:
        return np.asarray(tensors[name], dtype=np.float64)
    out = np.zeros(t.dims)
    flat, row = np.asarray(tensors[name]).reshape(-1), 0
    _, h, _, d = t.dims
    for b, n in enumerate(lengths):
        out[b, :, :n] = (
            flat[row * h * d : (row + n) * h * d].reshape(n, h, d).transpose(1, 0, 2)
        )
        row += n
    return out


def loop_reference(req, tensors):
    """Scalar fp64 hipDNN forward; rows past a batch's length: O = 0, LSE = -inf."""
    batch, h_q, s_q, d = req.q.dims
    h_k, s_kv, h_v, d_v = req.k.dims[1], req.k.dims[2], req.v.dims[1], req.v.dims[3]
    len_q = _lengths(req, tensors, "seq_len_q", "ragged_offset_q", s_q)
    len_kv = _lengths(req, tensors, "seq_len_kv", "ragged_offset_k", s_kv)
    ragged_q = np.diff(tensors["ragged_offset_q"]) if req.q.ragged else None
    ragged_k = np.diff(tensors["ragged_offset_k"]) if req.k.ragged else None
    q = _unpack(req, tensors, "q", ragged_q)
    k = _unpack(req, tensors, "k", ragged_k)
    v = _unpack(req, tensors, "v", ragged_k)
    scale = (
        float(np.asarray(tensors["scale"]).reshape(-1)[0])
        if req.scale_source == "tensor"
        else req.scale
    )
    bias = None if req.bias is None else np.asarray(tensors["bias"], np.float64)
    drop = req.dropout
    explicit = drop is not None and drop.mask is not None
    if explicit:
        mask = np.asarray(tensors["dropout_mask"], np.float64)
        drop_scale = float(np.asarray(tensors["dropout_scale"]).reshape(-1)[0])
    elif drop is not None:
        rng = {
            "h_q": h_q,
            "s_q": s_q,
            "s_kv": s_kv,
            "p": drop.probability,
            "seed": int(tensors["dropout_seed"]),
            "offset": int(tensors["dropout_offset"]),
        }

    def descale(name, b, kv_head, heads):
        if req.fp8 is None or getattr(req.fp8, name) is None:
            return 1.0
        x = np.asarray(tensors[name]).reshape(-1)
        return (
            float(x[0]) if x.size == 1 else float(x.reshape(batch, heads)[b, kv_head])
        )

    o = np.zeros((batch, h_q, s_q, d_v))
    lse = np.full((batch, h_q, s_q, 1), -np.inf)
    for b in range(batch):
        sq, skv = int(len_q[b]), int(len_kv[b])
        for h in range(h_q):
            kh, vh = h // (h_q // h_k), h // (h_q // h_v)
            dqk = descale("descale_q", b, kh, h_k) * descale("descale_k", b, kh, h_k)
            dv = descale("descale_v", b, vh, h_v)
            for i in range(sq):
                scores = []
                for j in range(skv):
                    s = float(np.dot(q[b, h, i], k[b, kh, j])) * scale * dqk
                    if bias is not None:
                        dims = bias.shape
                        idx = (b, h, i, j)[4 - len(dims) :]
                        s += bias[tuple(0 if n == 1 else x for n, x in zip(dims, idx))]
                    if not hipdnn_keep(
                        i, j, sq, skv, req.diagonal, req.left_bound, req.right_bound
                    ):
                        s = -math.inf
                    scores.append(s)
                m = max(scores, default=-math.inf)
                if m == -math.inf:
                    continue
                p = [math.exp(s - m) for s in scores]
                total = sum(p)
                lse[b, h, i, 0] = m + math.log(total)
                if explicit:
                    # hipDNN's dropoutKeep: a batch or head dim of 1 broadcasts.
                    mb, mh = (0 if n == 1 else x for n, x in zip(mask.shape, (b, h)))
                    p = [x * mask[mb, mh, i, j] * drop_scale for j, x in enumerate(p)]
                elif drop is not None:
                    # Declared extents and in-sequence positions, also for a
                    # padded or ragged batch.
                    p = [
                        x / (1 - rng["p"]) if philox_keep(b, h, i, j, **rng) else 0.0
                        for j, x in enumerate(p)
                    ]
                o[b, h, i] = sum(p[j] / total * v[b, vh, j] for j in range(skv)) * dv
    return o, lse


def _check(req, tensors, atol=2e-5):
    got = sdpa_reference_from_request(req, tensors)
    want_o, want_lse = loop_reference(req, tensors)
    np.testing.assert_allclose(got["o"], want_o, atol=atol, rtol=0)
    np.testing.assert_array_equal(np.isfinite(got["stats"]), np.isfinite(want_lse))
    finite = np.isfinite(want_lse)
    np.testing.assert_allclose(
        got["stats"][finite], want_lse[finite], atol=atol, rtol=0
    )
    return got


REFERENCE_CASES = sorted(set(CASES) - set(NOT_IMPLEMENTED))


@pytest.mark.parametrize("name", REFERENCE_CASES)
def test_case_table_matches_loop_oracle(name):
    req = CASES[name]
    # crc32, not hash(): str hashes are randomized per process, so a failure
    # here could not be replayed.
    _check(req, make_tensors(req, seed=zlib.crc32(name.encode()) % 1000))


@pytest.mark.parametrize("name", sorted(NOT_IMPLEMENTED))
def test_unsupported_features_raise_by_name(name):
    req = CASES[name]
    with pytest.raises(NotImplementedError, match=NOT_IMPLEMENTED[name]):
        sdpa_reference_from_request(req, make_tensors(req))


@pytest.mark.parametrize("diagonal", ["top_left", "bottom_right"])
@pytest.mark.parametrize(
    "left, right", [(-1, 0), (1, 0), (2, 1), (1, 3), (3, -1), (1, -1), (4, 2)]
)
@pytest.mark.parametrize("s_q, s_kv", [(5, 5), (3, 7), (7, 3)])
def test_mask_agrees_with_hipdnn(diagonal, left, right, s_q, s_kv):
    o = _attention_rows(diagonal, left, right, s_q, s_kv)
    want = np.array(
        [
            [hipdnn_keep(q, k, s_q, s_kv, diagonal, left, right) for k in range(s_kv)]
            for q in range(s_q)
        ]
    )
    np.testing.assert_array_equal(o > 0, want)
    rows = want.any(axis=1)
    np.testing.assert_allclose(o[rows].sum(axis=1), 1.0, atol=1e-6)


@pytest.mark.parametrize(
    "left, kept",
    [
        # hipDNN's hand-checked cases (TestCpuFpReferenceSdpa's LeftBoundKeepsL
        # KeysIncludingDiagonalLikeCudnn): L = 2 at query 5 keeps {4, 5}; L = 1 keeps only the diagonal.
        (2, {4, 5}),
        (1, {5}),
        (6, {0, 1, 2, 3, 4, 5}),
    ],
)
def test_left_bound_keeps_l_keys_ending_at_the_diagonal(left, kept):
    o = _attention_rows("top_left", left, 0, 8, 8)
    assert set(np.flatnonzero(o[5] > 0).tolist()) == kept


def test_left_bound_zero_is_rejected():
    with pytest.raises(ValueError, match="left_bound"):
        make_request(left_bound=0)


def _attention_rows(diagonal, left, right, s_q, s_kv):
    """The oracle's attention matrix for one head.

    Q = 0 makes every kept score equal, and V = I_{s_kv} makes O[q] the
    attention row itself, so O > 0 exactly where the band keeps the key.
    """
    req = make_request(
        b=1,
        h_q=1,
        h_k=1,
        s_q=s_q,
        s_kv=s_kv,
        d=4,
        d_v=s_kv,
        diagonal=diagonal,
        left_bound=left,
        right_bound=right,
    )
    v = np.eye(s_kv, dtype=np.float32)[None, None]
    tensors = {"q": np.zeros((1, 1, s_q, 4)), "k": np.ones((1, 1, s_kv, 4)), "v": v}
    return sdpa_reference_from_request(req, tensors)["o"][0, 0]


def test_fully_masked_row_is_zero_and_minus_inf():
    # Bottom-right causal with s_q > s_kv leaves the first s_q - s_kv rows empty.
    req = make_request(s_q=6, s_kv=3, right_bound=0, diagonal="bottom_right")
    out = _check(req, make_tensors(req))
    assert np.all(out["o"][:, :, :3] == 0)
    assert np.all(out["stats"][:, :, :3] == -np.inf)
    assert np.all(np.isfinite(out["stats"][:, :, 3:]))


def test_padding_uses_effective_lengths_for_the_diagonal():
    seq = packed((2, 1, 1, 1), "int32")
    req = make_request(
        s_q=8,
        s_kv=8,
        right_bound=0,
        diagonal="bottom_right",
        seq_len_q=seq,
        seq_len_kv=seq,
    )
    tensors = make_tensors(req)
    tensors["seq_len_q"] = np.array([3, 8])
    tensors["seq_len_kv"] = np.array([6, 2])
    out = _check(req, tensors)
    np.testing.assert_array_equal(out["row_valid"][0], np.arange(8) < 3)
    assert np.all(out["o"][0, :, 3:] == 0) and np.all(out["stats"][0, :, 3:] == -np.inf)
    # Batch 0 is a 3x6 bottom-right problem: every row sees at least 4 keys, so
    # it must equal running that batch alone, unpadded.
    alone = make_request(b=1, s_q=3, s_kv=6, right_bound=0, diagonal="bottom_right")
    solo = sdpa_reference_from_request(
        alone,
        {n: tensors[n][:1, :, : (3 if n == "q" else 6)] for n in ("q", "k", "v")},
    )
    np.testing.assert_allclose(out["o"][:1, :, :3], solo["o"], atol=1e-6)


@pytest.mark.parametrize(
    "bias_dims",
    [
        (2, 4, 8, 8),
        (1, 4, 8, 8),
        (2, 1, 8, 8),
        (8, 8),
        (8, 1),
        (1, 8),
        (8,),
        (2, 1, 1, 8),
    ],
)
def test_bias_broadcast(bias_dims):
    req = make_request(right_bound=0, bias=SdpaBias(packed(bias_dims)))
    tensors = make_tensors(req)
    tensors["bias"] = (
        np.random.default_rng(1).standard_normal(bias_dims).astype(np.float32)
    )
    _check(req, tensors)


def test_gqa_with_different_k_and_v_heads():
    req = make_request(h_q=8, h_k=2, h_v=4, d=16, d_v=8, left_bound=2, right_bound=1)
    _check(req, make_tensors(req))


@pytest.mark.parametrize("per_head", [False, True])
def test_fp8_descales_index_by_kv_head(per_head):
    dims = (2, 2, 1, 1) if per_head else (1,)
    descale = SdpaFp8(
        descale_q=packed(dims), descale_k=packed(dims), descale_v=packed(dims)
    )
    req = make_request(
        h_q=4, h_k=2, dtype="fp8_e4m3", o=bshd(2, 4, 8, 16, "bf16"), fp8=descale
    )
    _check(req, make_tensors(req))


def test_scale_tensor_value_is_used():
    req = CASES["scale_tensor"]
    tensors = make_tensors(req)
    base = sdpa_reference_from_request(req, tensors)["o"]
    tensors["scale"] = np.array([2.0], np.float32)
    assert not np.allclose(sdpa_reference_from_request(req, tensors)["o"], base)
    _check(req, tensors)


def _to_buffer(logical: np.ndarray, t: SdpaTensor, pad: int = 0) -> np.ndarray:
    size = 1 + sum((n - 1) * s for n, s in zip(t.dims, t.strides)) + pad
    flat = np.full(size, np.nan, dtype=np.float32)
    view = np.lib.stride_tricks.as_strided(
        flat, shape=t.dims, strides=tuple(s * flat.itemsize for s in t.strides)
    )
    view[...] = logical
    return flat


@pytest.mark.parametrize("case", ["dense_bhsd", "batch_stride", "strided", "d_stride"])
def test_flat_buffers_are_read_through_strides(case):
    # Unused buffer slots hold NaN, so reading one poisons the output.
    req = CASES[case]
    logical = make_tensors(req)
    buffers = {
        n: _to_buffer(logical[n], getattr(req, n), pad=7) for n in ("q", "k", "v")
    }
    want = sdpa_reference_from_request(req, logical)
    got = sdpa_reference_from_request(req, buffers)
    np.testing.assert_array_equal(got["o"], want["o"])


def test_ragged_equals_padded():
    ragged = CASES["ragged"]
    tensors = make_tensors(ragged, seed=3)
    out = _check(ragged, tensors)
    # The same problem as dense operands plus seq_len tensors.
    seq = packed((2, 1, 1, 1), "int32")
    dense = make_request(seq_len_q=seq, seq_len_kv=seq)
    lq = np.diff(tensors["ragged_offset_q"])
    lk = np.diff(tensors["ragged_offset_k"])
    padded = {
        n: _unpack(ragged, tensors, n, lq if n == "q" else lk).astype(np.float32)
        for n in ("q", "k", "v")
    }
    padded.update(seq_len_q=lq, seq_len_kv=lk)
    np.testing.assert_allclose(
        sdpa_reference_from_request(dense, padded)["o"], out["o"], atol=1e-6
    )


def test_ragged_offsets_must_be_whole_rows():
    req = CASES["ragged"]
    tensors = make_tensors(req)
    tensors["ragged_offset_q"] = tensors["ragged_offset_q"] * 2 + 1
    tensors["q"] = np.zeros(10_000, np.float32)
    req = replace(req, q=replace(req.q, ragged_offset_multiplier=1))
    with pytest.raises(ValueError, match="whole sequence rows"):
        sdpa_reference_from_request(req, tensors)


def test_ragged_k_and_v_lengths_must_match():
    """A V packed with fewer tokens than K would pair a key with a zero value row."""
    req = CASES["ragged"]
    tensors = make_tensors(req)
    lengths = np.diff(tensors["ragged_offset_k"])
    lengths[0] -= 1
    tensors["ragged_offset_v"] = np.concatenate([[0], np.cumsum(lengths)])
    with pytest.raises(ValueError, match="ragged K lengths .* and V lengths"):
        sdpa_reference_from_request(req, tensors)


def test_seq_lengths_are_read_through_strides():
    """A (2, 1, 1, 1) length tensor with batch stride 2 over [3, 0, 5] is [3, 5]."""
    strided = SdpaTensor("int32", (2, 1, 1, 1), (2, 1, 1, 1))
    req = make_request(seq_len_q=strided, seq_len_kv=strided)
    tensors = make_tensors(req)
    tensors["seq_len_q"] = tensors["seq_len_kv"] = np.array([3, 0, 5])
    got = sdpa_reference_from_request(req, tensors)
    logical = dict(tensors, seq_len_q=np.array([3, 5]), seq_len_kv=np.array([3, 5]))
    seq = packed((2, 1, 1, 1), "int32")
    want = _check(replace(req, seq_len_q=seq, seq_len_kv=seq), logical)
    np.testing.assert_array_equal(got["row_valid"], want["row_valid"])
    np.testing.assert_array_equal(got["o"], want["o"])


def test_fp8_descales_are_read_through_strides():
    """Flattening a (B, H_kv) descale stored head-major would swap batches and heads."""
    t = SdpaTensor("fp32", (2, 2, 1, 1), (1, 2, 0, 0))
    req = make_request(
        h_q=4,
        h_k=2,
        dtype="fp8_e4m3",
        o=bshd(2, 4, 8, 16, "bf16"),
        fp8=SdpaFp8(descale_q=t, descale_k=t, descale_v=t),
    )
    logical = make_tensors(req)
    want = _check(req, logical)
    buffers = dict(logical)
    for name in ("descale_q", "descale_k", "descale_v"):
        buffers[name] = _to_buffer(logical[name], t)
    got = sdpa_reference_from_request(req, buffers)
    np.testing.assert_array_equal(got["o"], want["o"])


# --- malformed operands raise instead of reading the wrong elements ---------------

_SEQ = packed((2, 1, 1, 1), "int32")
_FP8 = {"dtype": "fp8_e4m3", "o": bshd(2, 4, 8, 16, "bf16")}

# (id, request, tensors to override, match). Offsets are in tokens; the ragged
# case's multiplier (H * D = 64) turns them into elements.
MALFORMED_OPERANDS = [
    (
        "flat_buffer_too_short",
        CASES["dense_bhsd"],
        {"q": np.zeros(10)},
        "buffer has 10",
    ),
    (
        "shape_not_logical_or_flat",
        CASES["dense_bhsd"],
        {"q": np.zeros((3, 5))},
        "neither the logical dims",
    ),
    (
        "ragged_offset_count",
        CASES["ragged"],
        {"ragged_offset_q": np.array([0, 3])},
        "B \\+ 1 = 3 entries, got 2",
    ),
    (
        "ragged_length_negative",
        CASES["ragged"],
        {"ragged_offset_q": np.array([0, 5, 3])},
        "\\[5, -2\\] must be in \\[0, S_max=8\\]",
    ),
    (
        "ragged_length_above_extent",
        CASES["ragged"],
        {"ragged_offset_q": np.array([0, 9, 10])},
        "\\[9, 1\\] must be in \\[0, S_max=8\\]",
    ),
    (
        "seq_len_above_extent",
        make_request(seq_len_q=_SEQ),
        {"seq_len_q": np.array([9, 2])},
        "\\[9, 2\\] must be in \\[0, 8\\]",
    ),
    (
        "seq_len_negative",
        make_request(seq_len_kv=_SEQ),
        {"seq_len_kv": np.array([-1, 2])},
        "\\[-1, 2\\] must be in \\[0, 8\\]",
    ),
    (
        "descale_size",
        make_request(fp8=SdpaFp8(descale_q=packed((3,))), **_FP8),
        {},
        "descale_q: must be a scalar or \\(B, H_kv, 1, 1\\)",
    ),
    (
        "seq_len_above_ragged_length",
        replace(CASES["ragged"], seq_len_q=_SEQ),
        {
            "q": np.zeros(7 * 64, np.float32),
            "ragged_offset_q": np.array([0, 3, 7]),
            "seq_len_q": np.array([4, 4]),
        },
        "seq_len_q \\[4, 4\\] exceeds the ragged lengths \\[3, 4\\]",
    ),
]


@pytest.mark.parametrize(
    "req, overrides, match",
    [row[1:] for row in MALFORMED_OPERANDS],
    ids=[row[0] for row in MALFORMED_OPERANDS],
)
def test_malformed_operands_are_rejected(req, overrides, match):
    tensors = make_tensors(req)
    tensors.update(overrides)
    with pytest.raises(ValueError, match=match):
        sdpa_reference_from_request(req, tensors)


def test_ragged_operand_without_its_offsets_is_rejected():
    tensors = make_tensors(CASES["ragged"])
    del tensors["ragged_offset_q"]
    with pytest.raises(KeyError, match="needs tensors\\['ragged_offset_q'\\]"):
        sdpa_reference_from_request(CASES["ragged"], tensors)


def test_negative_strides_are_rejected():
    """``SdpaTensor`` rejects these first; the oracle reads requests by attribute,
    so a duck-typed request reaches this check."""
    with pytest.raises(ValueError, match="negative strides \\(-1,\\)"):
        strided_view("q", np.zeros(8, np.float32), 0, (2,), (-1,))


# --- seeded dropout --------------------------------------------------------------


def test_philox_matches_the_random123_known_answer():
    """Anchors the loop oracle's Philox to the published Philox4x32-10 vector."""
    assert philox_words(0, 0) == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]


@pytest.mark.parametrize(
    "name",
    ["dropout", "dropout_by_value", "dropout_ragged", "dropout_mask", "dropout_scale"],
)
def test_dropout_keeps_lse_and_drops_some_probabilities(name):
    """Seeded or explicit mask: O moves, LSE stays the pre-dropout one, and the
    case drops something (a keep-all mask would pass the oracle comparison too)."""
    req = CASES[name]
    tensors = make_tensors(req, seed=5)
    got = _check(req, tensors)
    off = sdpa_reference_from_request(replace(req, dropout=None), tensors)
    np.testing.assert_array_equal(got["stats"], off["stats"])
    assert not np.allclose(got["o"], off["o"])


def test_rng_dump_is_the_keep_mask_and_changes_nothing_else():
    """hipDNN reads the dump as the mask its reference applies, so the dump is
    the oracle's keep mask, and asking for it leaves O and LSE as they were."""
    req = CASES["rng_dump"]
    tensors = make_tensors(req, seed=5)
    got = sdpa_reference_from_request(req, tensors)
    plain = sdpa_reference_from_request(
        replace(req, dropout=replace(req.dropout, rng_dump=None)), tensors
    )
    batch, h_q, s_q, _ = req.q.dims
    expected = philox_keep_mask(
        batch,
        h_q,
        s_q,
        req.s_kv,
        req.dropout.probability,
        int(tensors["dropout_seed"]),
        int(tensors["dropout_offset"]),
    )
    np.testing.assert_array_equal(got["rng_dump"], expected.astype(np.float32))
    for name in ("o", "stats"):
        np.testing.assert_array_equal(got[name], plain[name])


def test_ragged_dropout_draws_the_padded_problems_mask():
    """A ragged batch and its padded rewrite draw the same mask: SEM-015 counts
    in-sequence positions over the declared extents, not packed tokens."""
    ragged = CASES["dropout_ragged"]
    tensors = make_tensors(ragged, seed=3)
    seq = packed((2, 1, 1, 1), "int32")
    dense = make_request(seq_len_q=seq, seq_len_kv=seq, dropout=ragged.dropout)
    lq = np.diff(tensors["ragged_offset_q"])
    lk = np.diff(tensors["ragged_offset_k"])
    padded = {
        n: _unpack(ragged, tensors, n, lq if n == "q" else lk).astype(np.float32)
        for n in ("q", "k", "v")
    }
    padded.update(
        seq_len_q=lq,
        seq_len_kv=lk,
        dropout_seed=tensors["dropout_seed"],
        dropout_offset=tensors["dropout_offset"],
    )
    np.testing.assert_allclose(
        sdpa_reference_from_request(dense, padded)["o"],
        sdpa_reference_from_request(ragged, tensors)["o"],
        atol=1e-6,
    )


def test_device_seed_and_offset_arrays_are_read_like_ints():
    req = CASES["dropout"]
    tensors = make_tensors(req, seed=2)
    arrays = dict(
        tensors,
        dropout_seed=np.array([tensors["dropout_seed"]], np.int64),
        dropout_offset=np.array([tensors["dropout_offset"]], np.int64),
    )
    np.testing.assert_array_equal(
        sdpa_reference_from_request(req, arrays)["o"],
        sdpa_reference_from_request(req, tensors)["o"],
    )


@pytest.mark.parametrize(
    "group",
    [
        replace(CASES["dropout"].dropout, probability=1.0),
        replace(CASES["dropout"].dropout, seed=None),
    ],
    ids=["probability_one", "seed_missing"],
)
def test_dropout_without_a_drawable_mask_is_rejected(group):
    req = replace(CASES["dense_bshd"], dropout=group)
    with pytest.raises(ValueError, match="dropout needs"):
        sdpa_reference_from_request(req, make_tensors(req))


# --- explicit mask ---------------------------------------------------------------


def test_explicit_mask_is_scaled_p_times_the_mask():
    """A mask of ones times scale s is O * s; a broadcast mask equals its
    expanded form."""
    req = CASES["dropout_scale"]
    tensors = make_tensors(req, seed=4)
    off = sdpa_reference_from_request(replace(req, dropout=None), tensors)
    ones = dict(tensors, dropout_mask=np.ones(req.dropout.mask.dims, np.float32))
    np.testing.assert_allclose(
        sdpa_reference_from_request(req, ones)["o"], off["o"] * 1.25, rtol=1e-6
    )
    full = replace(req, dropout=replace(req.dropout, mask=packed((2, 4, 8, 8))))
    expanded = dict(
        tensors, dropout_mask=np.broadcast_to(tensors["dropout_mask"], (2, 4, 8, 8))
    )
    np.testing.assert_array_equal(
        sdpa_reference_from_request(full, expanded)["o"],
        sdpa_reference_from_request(req, tensors)["o"],
    )


def test_explicit_mask_on_a_padded_batch_is_indexed_in_sequence():
    """Rows and keys past a batch's lengths do not read the mask; the rest
    read it at in-sequence positions of the declared extents."""
    seq = packed((2, 1, 1, 1), "int32")
    req = replace(CASES["dropout_mask"], seq_len_q=seq, seq_len_kv=seq)
    _check(req, make_tensors(req, seed=7))


def test_scale_without_a_mask_is_rejected():
    req = replace(
        CASES["dropout"], dropout=replace(CASES["dropout"].dropout, scale=packed((1,)))
    )
    with pytest.raises(ValueError, match="goes with an explicit mask"):
        sdpa_reference_from_request(req, make_tensors(req))
