# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU-only contracts for the key-permutation relation: token maps, fixture,
derived bound, analyzer, subject scope, and the checks of the compiled artifact.

The analyzer is exercised on outputs of ``_model_dense_run``, an FP32 model of
the dense kernel's single-pass online softmax. The model exists only in these
contracts. No GPU verdict uses it: the relation compares two subject outputs.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import itertools
import math
import re
import struct
from collections.abc import Callable
from decimal import Decimal, localcontext
from fractions import Fraction
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from rocke.core.llvm_profile import LLVM_FLAVORS
from rocke.numeric.bf16 import bf16_to_f32, f32_to_bf16

from ._analytical import _FORMAT, UniformCase, decode_bits, encode_bits
from ._dense_subject import (
    DENSE_SUBJECTS,
    PERMUTATION_SUBJECT_CASES,
    _validate_supported_case,
    _verify_resolved_spec,
    compile_dense_subject,
    resolve_dense_subject,
    softmax_scale,
)
from ._permutation import (
    _LATTICE_LIMIT,
    _LOG2E_UPPER,
    CANONICAL_SPAN,
    PERMUTATION_MUTATION_MAP,
    PERMUTATION_QUICK_CASES,
    PERMUTATION_QUICK_MAPS,
    PERMUTATION_SQUARE_BF16,
    PERMUTATION_SQUARE_FP16,
    PairingMutation,
    PermutationBound,
    PermutationCase,
    PermutationResult,
    TokenMap,
    analyze_permutation,
    format_permutation_result,
    format_slice_diagnostics,
    mutated_token_maps,
    permutation_bound,
    permutation_case_bound,
    permutation_inputs,
    permute_tokens,
    score_spread_bound,
    token_map,
)
from ._permutation_path import (
    _F32_INITIAL_MAX,
    _F32_ONE,
    REDERIVE,
    classify_unmasked_path,
    expected_chain_counts,
    expected_path_counts,
    fp_mode_violations,
    kernel_descriptor_words,
    trace_mfma_operands,
    unmasked_path_violations,
    verified_key_tiles,
)
from .test_contracts import _dotted_name, _fake_tuning_spec
from .test_permutation_dense import _unresponsive

_LOG2E = 1.4426950408889634
# KV tile of the shipped gfx942 dense default; the model also runs at half of it.
_MODEL_BLOCK_N = 64


def _case_id(case: PermutationCase) -> str:
    return case.case_id


# ---------------------------------------------------------------------------
# Token maps
# ---------------------------------------------------------------------------


def test_token_maps_pin_the_destination_to_source_convention() -> None:
    index = np.arange(37)
    assert np.array_equal(token_map("shift_one", 37), (index + 1) % 37)
    assert np.array_equal(token_map("reverse", 37), 36 - index)
    assert np.array_equal(token_map("cross_tile", 37), (index + CANONICAL_SPAN) % 37)
    # The 5-token tail span 32..36 moves to the front.
    assert np.array_equal(token_map("partial_final_tile", 37), (index + 32) % 37)
    assert token_map("partial_final_tile", 37)[:6].tolist() == [32, 33, 34, 35, 36, 0]
    assert token_map("adjacent_swap", 37).tolist() == [1, 0, *range(2, 37)]

    # Destination token k receives source token map[k], for every batch and head.
    tokens = np.arange(2 * 37 * 3 * 4, dtype=np.uint16).reshape(2, 37, 3, 4)
    moved = permute_tokens(tokens, token_map(TokenMap.SHIFT_ONE, 37))
    assert np.array_equal(moved[:, 0], tokens[:, 1])
    assert np.array_equal(moved[:, 36], tokens[:, 0])
    assert moved.flags.c_contiguous and moved.dtype == tokens.dtype


@pytest.mark.parametrize("seqlen_k", [2, 3, 17, 37, 64, 250, 256])
def test_every_applicable_token_map_is_a_nontrivial_permutation(seqlen_k: int) -> None:
    for kind in TokenMap:
        try:
            source = token_map(kind, seqlen_k)
        except ValueError:
            assert kind in {TokenMap.CROSS_TILE, TokenMap.PARTIAL_FINAL_TILE}
            continue
        assert np.array_equal(np.sort(source), np.arange(seqlen_k))
        assert not np.array_equal(source, np.arange(seqlen_k))


def test_token_maps_refuse_lengths_they_cannot_move() -> None:
    with pytest.raises(ValueError, match="at least two key tokens"):
        token_map("shift_one", 1)
    with pytest.raises(ValueError, match="more than 16 key tokens"):
        token_map("cross_tile", 16)
    with pytest.raises(ValueError, match="more than 16 key tokens"):
        token_map("partial_final_tile", 9)
    with pytest.raises(ValueError, match="partial final span"):
        token_map("partial_final_tile", 256)
    with pytest.raises(ValueError, match="unknown token map"):
        token_map("rotate", 8)
    with pytest.raises(ValueError, match="every key index exactly once"):
        permute_tokens(np.zeros((1, 4, 1, 2), dtype=np.uint16), np.array([0, 0, 1, 2]))
    with pytest.raises(ValueError, match=r"\[B, Sk, Hkv, D\]"):
        permute_tokens(np.zeros((4, 2), dtype=np.uint16), np.arange(2))


def test_pairing_mutations_always_separate_the_key_and_value_maps() -> None:
    identity = np.arange(256)
    reverse = token_map("reverse", 256)
    shift = token_map("shift_one", 256)

    key_map, value_map = mutated_token_maps("key_only", "reverse", 256)
    assert np.array_equal(key_map, reverse) and np.array_equal(value_map, identity)
    key_map, value_map = mutated_token_maps("value_only", "reverse", 256)
    assert np.array_equal(key_map, identity) and np.array_equal(value_map, reverse)
    key_map, value_map = mutated_token_maps("different_maps", "reverse", 256)
    assert np.array_equal(key_map, reverse) and np.array_equal(value_map, shift)
    key_map, value_map = mutated_token_maps("different_maps", "shift_one", 256)
    assert np.array_equal(key_map, shift) and np.array_equal(value_map, reverse)

    # With two tokens shift_one and reverse coincide, so V keeps the identity.
    key_map, value_map = mutated_token_maps("different_maps", "reverse", 2)
    assert key_map.tolist() == [1, 0] and value_map.tolist() == [0, 1]

    for seqlen_k in (2, 3, 37, 256):
        for mutation in PairingMutation:
            for kind in (TokenMap.SHIFT_ONE, TokenMap.REVERSE, TokenMap.ADJACENT_SWAP):
                key_map, value_map = mutated_token_maps(mutation, kind, seqlen_k)
                assert not np.array_equal(key_map, value_map)
    with pytest.raises(ValueError, match="unknown pairing mutation"):
        mutated_token_maps("drop_value", "reverse", 8)


def _commuting(pairings: np.ndarray, source: np.ndarray) -> np.ndarray:
    """Which rows of ``pairings`` commute with the map ``source``."""
    return np.all(pairings[:, source] == source[pairings], axis=1)


@pytest.mark.parametrize("seqlen_k", [6, 7, 8])
def test_quick_maps_leave_no_pairing_permutation_undetected(seqlen_k: int) -> None:
    """A kernel that pairs the score of key slot ``j`` with the value of slot
    ``sigma(j)``, for a fixed ``sigma``, satisfies the relation under a map for
    all inputs exactly when ``sigma`` commutes with it. The shifts and the
    reverse generate a dihedral group whose even-length centralizer still holds
    the half-sequence shift; the adjacent swap leaves only the identity. This is
    a statement in exact arithmetic about fixed slot maps: whether one fixture
    shows a given defect beyond the bound is a separate question."""
    pairings = np.array(list(itertools.permutations(range(seqlen_k))))
    dihedral = _commuting(pairings, token_map("shift_one", seqlen_k)) & _commuting(
        pairings, token_map("reverse", seqlen_k)
    )
    survivors = {tuple(row) for row in pairings[dihedral]}
    identity = tuple(range(seqlen_k))
    half_shift = tuple((np.arange(seqlen_k) + seqlen_k // 2) % seqlen_k)
    assert survivors == ({identity, half_shift} if seqlen_k % 2 == 0 else {identity})

    separated = dihedral & _commuting(pairings, token_map("adjacent_swap", seqlen_k))
    assert {tuple(row) for row in pairings[separated]} == {identity}


@pytest.mark.parametrize("seqlen_k", [3, 4, 5, 6])
def test_shift_and_swap_leave_no_pairing_map_undetected(seqlen_k: int) -> None:
    """The criterion does not need the pairing to be a bijection. Over all
    ``Sk**Sk`` maps, the ones commuting with ``shift_one`` are the ``Sk`` cyclic
    shifts, and the identity alone also commutes with ``adjacent_swap``."""
    pairings = np.array(list(itertools.product(range(seqlen_k), repeat=seqlen_k)))
    shifts = _commuting(pairings, token_map("shift_one", seqlen_k))
    index = np.arange(seqlen_k)
    assert {tuple(row) for row in pairings[shifts]} == {
        tuple((index + shift) % seqlen_k) for shift in range(seqlen_k)
    }
    separated = shifts & _commuting(pairings, token_map("adjacent_swap", seqlen_k))
    assert {tuple(row) for row in pairings[separated]} == {tuple(index)}


def test_two_tokens_are_outside_the_separation_argument() -> None:
    """With two tokens the three maps are one exchange, and exchanging the two
    values commutes with it: that pairing defect passes every map. A case must
    therefore have more than two tokens, and the lane requires more than 16."""
    exchange = token_map("shift_one", 2)
    assert np.array_equal(exchange, token_map("reverse", 2))
    assert np.array_equal(exchange, token_map("adjacent_swap", 2))
    pairings = np.array(list(itertools.product(range(2), repeat=2)))
    survivors = {tuple(row) for row in pairings[_commuting(pairings, exchange)]}
    assert survivors == {(0, 1), (1, 0)}
    with pytest.raises(ValueError, match="more than 16 key tokens"):
        PermutationCase(1, 4, 2, 2, 2, 8, "fp16").require_scope()


def test_quick_maps_hold_the_separating_set() -> None:
    assert len(set(PERMUTATION_QUICK_MAPS)) == len(PERMUTATION_QUICK_MAPS)
    assert {
        TokenMap.SHIFT_ONE,
        TokenMap.REVERSE,
        TokenMap.ADJACENT_SWAP,
    } <= set(PERMUTATION_QUICK_MAPS)
    for case in PERMUTATION_QUICK_CASES:
        for kind in PERMUTATION_QUICK_MAPS:
            token_map(kind, case.seqlen_k)
        # The mutations start from a map that moves every token.
        source = token_map(PERMUTATION_MUTATION_MAP, case.seqlen_k)
        assert not np.any(source == np.arange(case.seqlen_k))


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_inputs_are_exact_in_both_dtypes_and_on_the_contraction_lattice(
    case: PermutationCase,
) -> None:
    q, k, v = permutation_inputs(case)
    assert q.shape == case.output_shape
    assert k.shape == v.shape == case.key_shape
    for values in (q, k, v):
        assert values.dtype == np.float32
        for dtype in ("fp16", "bf16"):
            bits = encode_bits(values, dtype)
            assert np.array_equal(decode_bits(bits, dtype), values.astype(np.float64))
    for values in (q, k):
        eighths = values.astype(np.float64) * 8.0
        assert np.array_equal(eighths, np.round(eighths))
        assert np.max(np.abs(eighths)) <= _LATTICE_LIMIT
    assert set(np.unique(v).tolist()) == {-1.0, 1.0}
    # Every product is a multiple of 1/64 and every partial sum of a contraction
    # stays below 2**24 of them, so FP32 accumulates the scores exactly.
    assert case.head_dim * _LATTICE_LIMIT**2 <= 1 << 24


@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_inputs_are_nondegenerate(case: PermutationCase) -> None:
    """A broken pairing is visible only if the tokens differ: no zero query row,
    and no two equal key or value tokens within one batch element and KV head."""
    q, k, v = permutation_inputs(case)
    assert np.all(np.any(q != 0.0, axis=-1))
    for values in (k, v):
        for batch in range(case.batch):
            for head in range(case.nhead_k):
                rows = values[batch, :, head, :]
                assert len(np.unique(rows, axis=0)) == case.seqlen_k
    # Moderately concentrated attention: unit-scale Q and K, balanced V signs.
    for values in (q, k):
        assert abs(float(values.mean())) < 0.02
        assert 0.85 < float(values.std()) < 1.0
    assert abs(float(v.mean())) < 0.02


def test_inputs_do_not_depend_on_the_dtype_and_stay_pinned() -> None:
    fp16 = permutation_inputs(PERMUTATION_SQUARE_FP16)
    bf16 = permutation_inputs(PERMUTATION_SQUARE_BF16)
    digests = []
    for left, right in zip(fp16, bf16):
        assert np.array_equal(left, right)
        raw = encode_bits(left, "fp16").astype("<u2").tobytes()
        digests.append(hashlib.sha256(raw).hexdigest()[:16])
    assert digests == _INPUT_DIGESTS


# First 16 hex digits of the SHA-256 of the FP16 little-endian Q, K and V bits
# of the quick shape. The inputs are generated from an explicit integer hash; a
# change here changes what every launch of the lane reads.
_INPUT_DIGESTS = [
    "3c90c69242d0c3c6",
    "ff9062699a312ba1",
    "a83610710c22742d",
]


def test_case_scope_refuses_what_the_bound_does_not_cover() -> None:
    for case in PERMUTATION_QUICK_CASES:
        case.require_scope()
        assert case.mask == "none" and case.window == 0
    # Every quick map must exist; cross_tile needs more than 16 key tokens.
    for seqlen_k in (1, 2, CANONICAL_SPAN):
        with pytest.raises(ValueError, match="more than 16 key tokens"):
            PermutationCase(1, 4, seqlen_k, 2, 2, 8, "fp16").require_scope()
    PermutationCase(1, 4, CANONICAL_SPAN + 1, 2, 2, 8, "fp16").require_scope()
    with pytest.raises(ValueError, match="exact in FP32"):
        PermutationCase(1, 4, 32, 2, 2, 1 << 15, "fp16").require_scope()
    with pytest.raises(ValueError, match="multiple of nhead_k"):
        PermutationCase(1, 4, 4, 3, 2, 8, "fp16")
    with pytest.raises(ValueError, match="dtype must be one of"):
        PermutationCase(1, 4, 4, 2, 2, 8, "fp32")
    # The shape checks are the shared base's, so both lanes' cases refuse a
    # dimension that is not positive.
    shape = {
        "batch": 1,
        "seqlen_q": 32,
        "seqlen_k": 32,
        "nhead_q": 2,
        "nhead_k": 2,
        "head_dim": 8,
    }
    for name in shape:
        for value in (0, -1):
            changed = {**shape, name: value, "dtype": "fp16"}
            with pytest.raises(ValueError, match=f"{name} must be positive"):
                PermutationCase(**changed)
            with pytest.raises(ValueError, match=f"{name} must be positive"):
                UniformCase(**changed, mask="causal")
    assert len({case.case_id for case in PERMUTATION_QUICK_CASES}) == len(
        PERMUTATION_QUICK_CASES
    )


# ---------------------------------------------------------------------------
# Bound
# ---------------------------------------------------------------------------


def _quick_bound(case: PermutationCase, block_n: int = _MODEL_BLOCK_N):
    q, k, v = permutation_inputs(case)
    return permutation_case_bound(
        case,
        q,
        k,
        v,
        key_tiles=-(-case.seqlen_k // block_n),
        scale=softmax_scale(case),
    )


@pytest.mark.parametrize(
    "case,residual,magnitude",
    [
        (PERMUTATION_SQUARE_FP16, 2.136950539635555e-3, 1.001068475269818),
        (PERMUTATION_SQUARE_BF16, 1.5794141335453805e-2, 1.007897070667727),
    ],
    ids=["fp16", "bf16"],
)
def test_bound_pinned_values_at_the_quick_shape(
    case: PermutationCase, residual: float, magnitude: float
) -> None:
    """Four 64-key tiles, sign-valued V. A change here is a change of the
    derivation, never an adjustment to a measurement. The absolute budgets of
    FP32 underflow are below the resolution of these values."""
    bound = _quick_bound(case)
    assert bound.keys == 256 and bound.key_tiles == 4 and bound.value_max == 1.0
    assert bound.residual == pytest.approx(residual, rel=1e-9)
    assert bound.magnitude == pytest.approx(magnitude, rel=1e-12)


@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_bound_is_the_probability_cast_plus_the_output_store(
    case: PermutationCase,
) -> None:
    bound = _quick_bound(case)
    half_ulp = 2.0 ** -(_FORMAT[case.dtype][0] + 1)
    # One half-ULP of relative weight error from the probability cast, and one
    # half-ULP of the binade [1, 2): the largest output is just above one.
    assert bound.cast_term == half_ulp
    assert half_ulp < bound.output_term < half_ulp * (1.0 + 2.0**-10)
    assert 0.0 < bound.fp32_term < 0.15 * bound.per_run
    assert bound.per_run == pytest.approx(
        bound.cast_term + bound.output_term + bound.fp32_term, rel=1e-12
    )
    assert bound.residual == math.nextafter(2.0 * bound.per_run, math.inf)
    assert 1.0 + half_ulp < bound.magnitude < 1.0 + 3.0 * half_ulp


def test_bound_output_term_follows_the_binade_of_the_largest_output() -> None:
    args = {"keys": 256, "key_tiles": 4, "score_spread": 32.0}
    unit = permutation_bound("fp16", value_max=1.0, **args)
    below = permutation_bound("fp16", value_max=0.96875, **args)
    assert unit.output_term == pytest.approx(2.0**-11, rel=1e-3)
    assert below.output_term == pytest.approx(2.0**-12, rel=1e-3)


def test_bound_grows_with_every_input_statistic() -> None:
    args = {"keys": 256, "key_tiles": 4, "value_max": 1.0, "score_spread": 32.0}
    reference = permutation_bound("fp16", **args).residual
    for name, value in (
        ("keys", 512),
        ("key_tiles", 8),
        ("value_max", 1.5),
        ("score_spread", 64.0),
    ):
        assert permutation_bound("fp16", **{**args, name: value}).residual > reference
    assert permutation_bound("bf16", **args).residual > reference


@pytest.mark.parametrize(
    "override,match",
    [
        ({"keys": 1, "key_tiles": 1}, "at least two keys"),
        ({"keys": 250}, "multiple of 8"),
        ({"key_tiles": 0}, "key_tiles"),
        ({"key_tiles": 257}, "key_tiles"),
        ({"value_max": 0.0}, "value_max"),
        ({"value_max": 4096.0}, "value_max"),
        ({"score_spread": -1.0}, "score_spread"),
        ({"score_spread": math.inf}, "score_spread"),
        # (keys + key_tiles) u must stay below one, and the normalizer error
        # below one, so that the computed normalizer is positive.
        ({"keys": 1 << 23, "key_tiles": 1}, "too many keys"),
        ({"keys": 1 << 22, "key_tiles": 1}, "normalizer error bound"),
    ],
)
def test_bound_refuses_arguments_outside_its_derivation(override, match: str) -> None:
    args = {"keys": 256, "key_tiles": 4, "value_max": 1.0, "score_spread": 32.0}
    with pytest.raises(ValueError, match=match):
        permutation_bound("fp16", **{**args, **override})
    with pytest.raises(ValueError, match="dtype must be one of"):
        permutation_bound("fp32", **args)


def _head_scores(
    case: PermutationCase, q: np.ndarray, k: np.ndarray, *, head: int
) -> np.ndarray:
    """Log2-domain scores ``[Sq, Sk]`` of one query head of batch 0, in FP64."""
    kv_head = head // (case.nhead_q // case.nhead_k)
    products = (
        q[0, :, head, :].astype(np.float64) @ k[0, :, kv_head, :].astype(np.float64).T
    )
    return products * (softmax_scale(case) * _LOG2E)


def _ideal_weights(
    case: PermutationCase, q: np.ndarray, k: np.ndarray, *, head: int
) -> np.ndarray:
    """Normalized ideal weights ``[Sq, Sk]`` of one query head of batch 0:
    ``exp2(s - max)`` on the FP32 scores, evaluated in FP64."""
    kv_head = head // (case.nhead_q // case.nhead_k)
    products = (
        q[0, :, head, :].astype(np.float64) @ k[0, :, kv_head, :].astype(np.float64).T
    )
    scale = np.float32(np.float32(softmax_scale(case)) * np.float32(_LOG2E))
    scores = (products.astype(np.float32) * scale).astype(np.float64)
    weights = np.exp2(scores - scores.max(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def _exact_defect_residual(
    case: PermutationCase,
    inputs: tuple[np.ndarray, np.ndarray, np.ndarray],
    pairing: np.ndarray,
    source: np.ndarray,
) -> np.ndarray:
    """Exact-arithmetic residual ``[Sq, Hq, D]`` between the base and the
    permuted run of a kernel with the fixed pairing defect ``pairing``:
    ``sum_i P_i (V[pairing[i]] - V[conjugated[i]])``, where ``conjugated`` is
    ``source o pairing o source^-1``."""
    q, k, v = inputs
    conjugated = source[pairing[np.argsort(source)]]
    group = case.nhead_q // case.nhead_k
    residual = np.empty(case.output_shape[1:], dtype=np.float64)
    for head in range(case.nhead_q):
        values = v[0, :, head // group, :].astype(np.float64)
        residual[:, head, :] = _ideal_weights(case, q, k, head=head) @ (
            values[pairing] - values[conjugated]
        )
    return residual


@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_score_spread_bound_covers_every_row_of_the_fixture(
    case: PermutationCase,
) -> None:
    q, k, _ = permutation_inputs(case)
    scale = softmax_scale(case)
    spread = score_spread_bound(q, k, scale)
    largest = max(
        float(np.max(np.ptp(_head_scores(case, q, k, head=head), axis=1)))
        for head in range(case.nhead_q)
    )
    assert largest < spread < 4.0 * largest

    ones = np.ones((1, 1, 1, 4), dtype=np.float32)
    assert score_spread_bound(ones, 2.0 * ones, 0.5) == pytest.approx(
        2.0 * 2.0 * 4.0 * 0.5 * _LOG2E, rel=1e-5
    )
    with pytest.raises(ValueError, match="scale must be positive"):
        score_spread_bound(ones, ones, 0.0)


def _log2e_enclosure() -> tuple[Fraction, Fraction]:
    """Rationals below and above ``log2(e) = 1 / ln(2)``, from ``ln(2)``
    correctly rounded to 50 digits."""
    with localcontext() as context:
        context.prec = 50
        ln2 = Fraction(Decimal(2).ln())
    slack = Fraction(1, 10**45)
    return 1 / (ln2 + slack), 1 / (ln2 - slack)


def _largest_squared_norm(values: np.ndarray) -> Fraction:
    """Largest squared row norm, exactly. Each square is a multiple of 1/64 and
    a row sum stays far below 2**53 of them, so FP64 adds them without error."""
    squares = np.square(values.astype(np.float64))
    assert np.array_equal(squares * 64.0, np.rint(squares * 64.0))
    return Fraction(float(np.max(squares.sum(axis=-1))))


# The certified spread of the quick fixture, in log2 units.
_QUICK_SPREAD = 31.850582527868095


def test_score_spread_bound_is_certified_from_above() -> None:
    """The tolerance grows with the spread, so the host value must not fall
    below the mathematical bound ``2 |q| |k| scale log2(e) (1 + 2**-20)``. The
    comparison is between exact rationals: both sides squared, the norms from
    exact sums, ``log2(e)`` from an enclosure the implementation does not use."""
    case = PERMUTATION_SQUARE_FP16
    q, k, _ = permutation_inputs(case)
    scale = softmax_scale(case)
    spread = score_spread_bound(q, k, scale)
    log2e_low, log2e_high = _log2e_enclosure()
    assert log2e_high <= _LOG2E_UPPER < log2e_low * (1 + Fraction(1, 10**15))

    norms = _largest_squared_norm(q) * _largest_squared_norm(k)
    factor = 2 * Fraction(scale) * (1 + Fraction(1, 2**20))
    exact = norms * factor**2 * log2e_high**2
    assert Fraction(spread) ** 2 >= exact
    assert Fraction(spread) ** 2 < exact * (1 + Fraction(1, 10**9)) ** 2
    # The value the quick bounds are evaluated at; the dtype does not enter.
    assert spread == pytest.approx(_QUICK_SPREAD, rel=1e-12)
    q_bf16, k_bf16, _ = permutation_inputs(PERMUTATION_SQUARE_BF16)
    assert spread == score_spread_bound(q_bf16, k_bf16, scale)


@pytest.mark.parametrize(
    "value,match",
    [
        (0.3, "is not on the lattice"),
        (1.0 / 16.0, "is not on the lattice"),
        (3.125, "is not on the lattice"),
        (math.inf, "is not finite"),
        (math.nan, "is not finite"),
    ],
)
def test_score_spread_bound_refuses_what_it_cannot_certify(
    value: float, match: str
) -> None:
    """An input off the lattice has no exact norm here, so there is no spread
    and no bound: the lane fails before it launches."""
    case = PERMUTATION_SQUARE_FP16
    q, k, v = permutation_inputs(case)
    scale = softmax_scale(case)
    for name in ("Q", "K"):
        changed = {"Q": q.copy(), "K": k.copy()}
        changed[name][0, 3, 1, 2] = value
        with pytest.raises(ValueError, match=f"{name} {match}"):
            score_spread_bound(changed["Q"], changed["K"], scale)
        with pytest.raises(ValueError, match="cannot certify the score spread"):
            permutation_case_bound(
                case, changed["Q"], changed["K"], v, key_tiles=4, scale=scale
            )
    if not math.isfinite(value):
        bad = v.copy()
        bad[0, 3, 1, 2] = value
        with pytest.raises(ValueError, match="V is not finite"):
            permutation_case_bound(case, q, k, bad, key_tiles=4, scale=scale)


# ---------------------------------------------------------------------------
# Analyzer
# ---------------------------------------------------------------------------


def _constant_output(case: PermutationCase, value: float) -> np.ndarray:
    return encode_bits(np.full(case.output_shape, value, dtype=np.float32), case.dtype)


def _with_value(bits: np.ndarray, index, value: float, dtype: str) -> np.ndarray:
    changed = bits.copy()
    changed[index] = encode_bits(np.array([value], dtype=np.float32), dtype)[0]
    return changed


@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_analyzer_separates_residuals_at_the_bound(case: PermutationCase) -> None:
    bound = _quick_bound(case)
    base = _constant_output(case, 0.25)
    clean = analyze_permutation(case, bound, base, base.copy())
    assert not clean.violations
    assert clean.max_abs == 0.0 and clean.bound_ratio == 0.0
    # Identical outputs are what an ignored pairing mutation looks like.
    assert len(clean.unresponsive_heads) == case.batch * case.nhead_q

    # The largest power of two inside the bound passes; twice it fails.
    inside = 2.0 ** math.floor(math.log2(bound.residual))
    index = (0, 17, 5, 33)
    passing = analyze_permutation(
        case, bound, base, _with_value(base, index, 0.25 + inside, case.dtype)
    )
    assert not passing.violations
    assert passing.max_abs == inside and passing.worst_coordinate == index
    assert passing.signed_at_worst == -inside

    failing = analyze_permutation(
        case, bound, base, _with_value(base, index, 0.25 - 2.0 * inside, case.dtype)
    )
    assert failing.exceed_count == 1 and failing.worst_coordinate == index
    assert failing.signed_at_worst == 2.0 * inside
    assert any(item.startswith("residual=") for item in failing.violations)
    assert failing.head_exceed_counts[0][5] == 1
    assert (0, 5) not in failing.unresponsive_heads
    assert len(failing.unresponsive_heads) == case.batch * case.nhead_q - 1
    assert "residual=" in format_permutation_result(failing)


@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_analyzer_rejects_invalid_and_oversized_outputs(case: PermutationCase) -> None:
    bound = _quick_bound(case)
    base = _constant_output(case, 0.25)
    unwritten = base.copy()
    unwritten[0, 3, 1, 2] = {"fp16": 0x7E00, "bf16": 0x7FC0}[case.dtype]
    unwritten[0, 4, 1, 2] = {"fp16": 0x7C00, "bf16": 0x7F80}[case.dtype]
    result = analyze_permutation(case, bound, base, unwritten)
    assert result.invalid_count == 2 and "invalid=2" in result.violations
    assert result.exceed_count == 0 and result.max_abs == 0.0

    # A blow-up both launches share cancels in the residual; the magnitude guard
    # sees it.
    large = _constant_output(case, 1.5)
    result = analyze_permutation(case, bound, large, large.copy())
    assert result.exceed_count == 0
    assert result.magnitude_count == 2 * large.size
    assert any(item.startswith("magnitude>") for item in result.violations)
    # One representable step above one is still inside the guard.
    top = _constant_output(case, 1.0 + 2.0 ** -_FORMAT[case.dtype][0])
    assert not analyze_permutation(case, bound, top, top.copy()).violations


@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_analyzer_reports_drift_diagnostics_per_head(case: PermutationCase) -> None:
    """Per (batch, query head): the largest and the root-mean-square residual
    over the bound, the largest stored magnitude over the guard, and the count
    of residuals beyond half the bound. None of them is a verdict."""
    bound = _quick_bound(case)
    base = _constant_output(case, 0.25)
    inside = 2.0 ** math.floor(math.log2(bound.residual))
    other = _with_value(base, (0, 17, 5, 33), 0.25 + inside, case.dtype)
    other = _with_value(other, (0, 40, 5, 2), 0.25 - inside / 4.0, case.dtype)
    result = analyze_permutation(case, bound, base, other)
    assert not result.violations
    assert [(item.batch, item.head) for item in result.slices] == [
        (batch, head) for batch in range(case.batch) for head in range(case.nhead_q)
    ]

    size = case.seqlen_q * case.head_dim
    moved = result.slices[5]
    assert moved.max_ratio == inside / bound.residual and 0.5 < moved.max_ratio <= 1.0
    assert moved.worst_coordinate == (17, 33) and moved.signed_at_worst == -inside
    # Only the larger of the two residuals is beyond half the bound.
    assert moved.half_count == 1
    assert moved.rms_ratio == pytest.approx(
        math.sqrt((inside**2 + (inside / 4.0) ** 2) / size) / bound.residual
    )
    assert moved.mean_signed == pytest.approx((-inside + inside / 4.0) / size)
    assert moved.guard_ratio == (0.25 + inside) / bound.magnitude

    still = result.slices[0]
    assert still.max_ratio == still.rms_ratio == 0.0 and still.half_count == 0
    assert still.mean_signed == 0.0 and still.guard_ratio == 0.25 / bound.magnitude

    lines = format_slice_diagnostics(result).splitlines()
    assert len(lines) == case.batch * case.nhead_q
    assert lines[5].startswith(f"  b0:h5 r_max={moved.max_ratio:.3g} ")
    assert "n_half=1 at q:d=17:33" in lines[5]

    # The diagnostics do not replace the verdicts: a residual beyond the bound
    # and a magnitude beyond the guard are still violations.
    failing = analyze_permutation(
        case, bound, base, _with_value(base, (0, 17, 5, 33), 1.5, case.dtype)
    )
    assert failing.slices[5].max_ratio > 1.0 and failing.slices[5].guard_ratio > 1.0
    assert {item.split("=")[0].split(">")[0] for item in failing.violations} == {
        "magnitude",
        "residual",
    }


def test_analyzer_validates_its_inputs() -> None:
    case = PERMUTATION_SQUARE_FP16
    bound = _quick_bound(case)
    base = _constant_output(case, 0.25)
    with pytest.raises(ValueError, match="raw uint16 bits"):
        analyze_permutation(case, bound, base.astype(np.float16), base)
    with pytest.raises(ValueError, match="other output shape"):
        analyze_permutation(case, bound, base, base[:, :-1])
    with pytest.raises(ValueError, match="bound dtype"):
        analyze_permutation(case, _quick_bound(PERMUTATION_SQUARE_BF16), base, base)


# ---------------------------------------------------------------------------
# FP32 model of the single-pass dense kernel
# ---------------------------------------------------------------------------


def _round_to(values: np.ndarray, dtype: str) -> np.ndarray:
    """Round FP32 values to the subject dtype (nearest-even), back in FP32."""
    if dtype == "fp16":
        return values.astype(np.float16).astype(np.float32)
    return bf16_to_f32(f32_to_bf16(values)).reshape(values.shape).astype(np.float32)


def _store(values: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "fp16":
        return values.astype(np.float16).view(np.uint16)
    return f32_to_bf16(values).reshape(values.shape)


def _model_dense_run(
    case: PermutationCase,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    block_n: int = _MODEL_BLOCK_N,
    value_token_offset: int = 0,
    pairing: np.ndarray | None = None,
) -> np.ndarray:
    """Model one launch: per KV tile the running maximum, ``exp2(s - m)`` in FP32,
    the normalizer over uncast weights, the accumulator over weights cast to the
    subject dtype, both rescaled by ``exp2(m_old - m_new)``; then one reciprocal
    and one output conversion.

    ``pairing`` models a fixed pairing defect: the score of key slot ``j`` meets
    the value of slot ``pairing[j]``. ``value_token_offset`` is the cyclic case
    ``pairing[j] = j + offset``."""
    out = np.empty(case.output_shape, dtype=np.uint16)
    group = case.nhead_q // case.nhead_k
    qk_scale = np.float32(np.float32(softmax_scale(case)) * np.float32(_LOG2E))
    if pairing is None:
        pairing = (np.arange(case.seqlen_k) + value_token_offset) % case.seqlen_k
    for batch in range(case.batch):
        for head in range(case.nhead_q):
            keys = k[batch, :, head // group, :].astype(np.float64)
            values = v[batch, :, head // group, :][pairing]
            scores = (q[batch, :, head, :].astype(np.float64) @ keys.T).astype(
                np.float32
            ) * qk_scale
            running_max = np.full(case.seqlen_q, -1e30, dtype=np.float32)
            normalizer = np.zeros(case.seqlen_q, dtype=np.float32)
            accumulator = np.zeros((case.seqlen_q, case.head_dim), dtype=np.float32)
            for first in range(0, case.seqlen_k, block_n):
                tile = scores[:, first : first + block_n]
                new_max = np.maximum(running_max, tile.max(axis=1))
                rescale = np.exp2(running_max - new_max)
                weights = np.exp2(tile - new_max[:, None])
                normalizer = normalizer * rescale + weights.sum(
                    axis=1, dtype=np.float32
                )
                accumulator = accumulator * rescale[:, None] + (
                    _round_to(weights, case.dtype) @ values[first : first + block_n]
                )
                running_max = new_max
            reciprocal = np.float32(1.0) / normalizer
            out[batch, :, head, :] = _store(
                (accumulator * reciprocal[:, None]).astype(np.float32), case.dtype
            )
    return out


def _model_pair(
    case: PermutationCase,
    key_map: np.ndarray,
    value_map: np.ndarray,
    *,
    block_n: int = _MODEL_BLOCK_N,
    value_token_offset: int = 0,
    pairing: np.ndarray | None = None,
    inputs: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
) -> PermutationResult:
    """Model a base launch and a transformed one and analyze the pair against
    the bound evaluated for the same inputs and tile."""
    q, k, v = permutation_inputs(case) if inputs is None else inputs
    bound = permutation_case_bound(
        case,
        q,
        k,
        v,
        key_tiles=-(-case.seqlen_k // block_n),
        scale=softmax_scale(case),
    )
    settings = {
        "block_n": block_n,
        "value_token_offset": value_token_offset,
        "pairing": pairing,
    }
    base = _model_dense_run(case, q, k, v, **settings)
    other = _model_dense_run(
        case, q, permute_tokens(k, key_map), permute_tokens(v, value_map), **settings
    )
    return analyze_permutation(case, bound, base, other)


@pytest.mark.parametrize("block_n", [_MODEL_BLOCK_N, _MODEL_BLOCK_N // 2])
@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_modeled_joint_permutations_stay_inside_the_bound(
    case: PermutationCase, block_n: int
) -> None:
    for kind in PERMUTATION_QUICK_MAPS:
        source = token_map(kind, case.seqlen_k)
        result = _model_pair(case, source, source, block_n=block_n)
        assert not result.violations, (kind.value, format_permutation_result(result))
        assert result.bound_ratio < 1.0


def _late_maximum_inputs(
    case: PermutationCase, level: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nonnegative Q and a last key that is ``level`` in every dimension, so that
    key holds every row's largest score. The base launch meets the maximum in
    its last tile and the reversed launch in its first."""
    q, k, v = permutation_inputs(case)
    k = k.copy()
    k[:, -1] = level
    return np.abs(q), k, v


def _sharp_inputs(
    case: PermutationCase,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Q doubled and clipped to the lattice range: a wider logit spread."""
    q, k, v = permutation_inputs(case)
    return np.clip(2.0 * q, -3.0, 3.0).astype(np.float32), k, v


# Inputs away from the fixture. At level 1 the last key holds about half of a
# row's probability; at level 1.5 nearly all of it, and a third of the other
# weights fall below the FP16 normal range.
_ADVERSARIAL_INPUTS = {
    "late-maximum": lambda case: _late_maximum_inputs(case, 1.0),
    "dominant-late-key": lambda case: _late_maximum_inputs(case, 1.5),
    "sharp": _sharp_inputs,
}


@pytest.mark.parametrize("profile", sorted(_ADVERSARIAL_INPUTS))
@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_modeled_adversarial_rows_stay_inside_their_bound(
    case: PermutationCase, profile: str
) -> None:
    """The bound is evaluated for the adversarial inputs, not for the fixture:
    a wider score spread widens it only through the FP32 remainder."""
    inputs = _ADVERSARIAL_INPUTS[profile](case)
    for values in inputs:
        encode_bits(values, case.dtype)
    if profile != "sharp":
        scores = _head_scores(case, inputs[0], inputs[1], head=0)
        assert np.all(np.argmax(scores, axis=1) == case.seqlen_k - 1)
        weights = np.exp2(scores - scores.max(axis=1, keepdims=True))
        subnormal = float(np.mean(weights < 2.0**-14))
        assert (subnormal > 0.25) == (profile == "dominant-late-key")
    fixture = _quick_bound(case)
    for kind in PERMUTATION_QUICK_MAPS:
        source = token_map(kind, case.seqlen_k)
        result = _model_pair(case, source, source, inputs=inputs)
        assert not result.violations, (kind.value, format_permutation_result(result))
        assert fixture.residual <= result.bound < 1.1 * fixture.residual
    # The mutations stay visible on concentrated rows.
    key_map, value_map = mutated_token_maps(
        PairingMutation.KEY_ONLY, PERMUTATION_MUTATION_MAP, case.seqlen_k
    )
    assert not _model_pair(case, key_map, value_map, inputs=inputs).unresponsive_heads


def _single_slot_defect(case: PermutationCase) -> np.ndarray:
    """A fixed pairing defect in one slot: key slot 5 meets the value of slot
    200. Every other slot is paired correctly."""
    pairing = np.arange(case.seqlen_k)
    pairing[5] = 200
    return pairing


def _stored_residual(
    case: PermutationCase,
    inputs: tuple[np.ndarray, np.ndarray, np.ndarray],
    pairing: np.ndarray,
    source: np.ndarray,
) -> np.ndarray:
    """Stored base-minus-permuted residual ``[Sq, Hq, D]`` of the modeled kernel
    with the pairing defect."""
    q, k, v = inputs
    base = _model_dense_run(case, q, k, v, pairing=pairing)
    other = _model_dense_run(
        case, q, permute_tokens(k, source), permute_tokens(v, source), pairing=pairing
    )
    return (decode_bits(base, case.dtype) - decode_bits(other, case.dtype))[0]


@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_fixed_pairing_defect_residual_follows_the_conjugated_map(
    case: PermutationCase,
) -> None:
    """What the relation measures on a faulty kernel is the difference of two
    faulty runs, not the distance to a correct output. A defect in slot ``a``
    moves key ``a`` in the base run and the key that sits in slot ``a`` in the
    permuted run; the two contributions add or cancel. The stored residual is
    within the bound of that exact residual, so a defect is certainly visible
    only when its exact residual exceeds twice the bound."""
    inputs = permutation_inputs(case)
    bound = _quick_bound(case)
    pairing = _single_slot_defect(case)
    values = inputs[2][0].astype(np.float64)
    for kind in PERMUTATION_QUICK_MAPS:
        source = token_map(kind, case.seqlen_k)
        conjugated = source[pairing[np.argsort(source)]]
        moved = np.flatnonzero(pairing != conjugated).tolist()
        exact = _exact_defect_residual(case, inputs, pairing, source)
        stored = _stored_residual(case, inputs, pairing, source)
        assert np.max(np.abs(stored - exact)) <= bound.residual
        result = _model_pair(case, source, source, pairing=pairing)
        if kind is TokenMap.ADJACENT_SWAP:
            # Slots 5 and 200 are fixed by this map: the defect commutes with it.
            assert moved == [] and not np.any(exact)
            assert not result.violations
            continue
        assert moved == sorted({5, int(source[5])})
        assert np.max(np.abs(exact)) > 2.0 * bound.residual
        assert result.violations, (kind.value, format_permutation_result(result))
        if kind is TokenMap.SHIFT_ONE:
            # Head 0: the base-run term alone, against the two-term residual.
            first = _ideal_weights(case, inputs[0], inputs[1], head=0)[:, 5:6] * (
                values[200, 0] - values[5, 0]
            )
            assert np.any(np.abs(exact[:, 0]) < np.abs(first))
            assert np.any(np.abs(exact[:, 0]) > np.abs(first))


def test_pairing_defect_on_low_weight_keys_stays_inside_the_bound() -> None:
    """The limit of the relation. On rows where one key holds nearly all the
    probability, the same single-slot defect moves the BF16 output by less than
    the bound under every map and passes; the FP16 bound is tight enough to
    reject it."""
    for case, visible in (
        (PERMUTATION_SQUARE_BF16, False),
        (PERMUTATION_SQUARE_FP16, True),
    ):
        inputs = _ADVERSARIAL_INPUTS["dominant-late-key"](case)
        pairing = _single_slot_defect(case)
        for kind in (TokenMap.SHIFT_ONE, TokenMap.REVERSE, TokenMap.CROSS_TILE):
            source = token_map(kind, case.seqlen_k)
            result = _model_pair(case, source, source, pairing=pairing, inputs=inputs)
            exact = np.max(
                np.abs(_exact_defect_residual(case, inputs, pairing, source))
            )
            assert exact > 0.0
            assert bool(result.violations) == visible, (case.dtype, kind.value)
            assert (exact > 2.0 * result.bound) == visible


def _argmax_value_outputs(
    case: PermutationCase, q: np.ndarray, k: np.ndarray, v: np.ndarray
) -> np.ndarray:
    """Outputs of a kernel that returns the value of each row's highest-scoring
    key, averaged over ties: a pairing that depends on the inputs and moves with
    them. Breaking ties by slot index instead would not move with them."""
    out = np.empty(case.output_shape, dtype=np.float32)
    group = case.nhead_q // case.nhead_k
    for head in range(case.nhead_q):
        scores = _head_scores(case, q, k, head=head)
        best = (scores == scores.max(axis=1, keepdims=True)).astype(np.float64)
        values = v[0, :, head // group, :].astype(np.float64)
        out[0, :, head, :] = (best @ values) / best.sum(axis=1, keepdims=True)
    return _store(out, case.dtype)


@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_equivariant_pairing_defect_is_outside_the_relation(
    case: PermutationCase,
) -> None:
    """The separation argument covers fixed slot maps only. A wrong pairing that
    is chosen from the inputs and is carried along by every permutation, here
    "the value of the highest-scoring key", satisfies every joint permutation
    exactly and responds to every mutation: the lane passes it."""
    q, k, v = permutation_inputs(case)
    bound = _quick_bound(case)
    base = _argmax_value_outputs(case, q, k, v)
    for kind in PERMUTATION_QUICK_MAPS:
        source = token_map(kind, case.seqlen_k)
        other = _argmax_value_outputs(
            case, q, permute_tokens(k, source), permute_tokens(v, source)
        )
        result = analyze_permutation(case, bound, base, other)
        assert not result.violations and result.max_abs == 0.0
    for mutation in PairingMutation:
        key_map, value_map = mutated_token_maps(
            mutation, PERMUTATION_MUTATION_MAP, case.seqlen_k
        )
        other = _argmax_value_outputs(
            case, q, permute_tokens(k, key_map), permute_tokens(v, value_map)
        )
        assert not analyze_permutation(case, bound, base, other).unresponsive_heads


@pytest.mark.parametrize("mutation", list(PairingMutation))
@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_modeled_pairing_mutations_reach_every_head(
    case: PermutationCase, mutation: PairingMutation
) -> None:
    key_map, value_map = mutated_token_maps(
        mutation, PERMUTATION_MUTATION_MAP, case.seqlen_k
    )
    result = _model_pair(case, key_map, value_map)
    assert result.violations
    assert not result.unresponsive_heads, format_permutation_result(result)
    # Far beyond the bound, not marginally: the verdict does not hinge on it.
    assert result.bound_ratio > 10.0


@pytest.mark.parametrize("case", PERMUTATION_QUICK_CASES, ids=_case_id)
def test_modeled_pairing_defects_need_the_whole_map_set(case: PermutationCase) -> None:
    """A value read one tile ahead commutes with every cyclic shift, and one read
    half a sequence ahead also commutes with the reverse. Each defect is caught,
    but not by the same map."""

    def failing_maps(offset: int) -> set[TokenMap]:
        failed = set()
        for kind in PERMUTATION_QUICK_MAPS:
            source = token_map(kind, case.seqlen_k)
            if _model_pair(case, source, source, value_token_offset=offset).violations:
                failed.add(kind)
        return failed

    assert failing_maps(_MODEL_BLOCK_N) == {TokenMap.REVERSE, TokenMap.ADJACENT_SWAP}
    assert failing_maps(case.seqlen_k // 2) == {TokenMap.ADJACENT_SWAP}


def _result(*, exceed: bool, heads: tuple[tuple[int, ...], ...]) -> PermutationResult:
    return PermutationResult(
        violations=("residual=0.5>0.002 at 9",) if exceed else (),
        invalid_count=0,
        magnitude_count=0,
        exceed_count=9 if exceed else 0,
        head_exceed_counts=heads,
        max_abs=0.5 if exceed else 0.0,
        worst_coordinate=(0, 0, 0, 0),
        signed_at_worst=0.5 if exceed else 0.0,
        mean_signed=0.0,
        rms=0.0,
        bound=0.002,
    )


def test_unresponsive_mutation_blames_failing_joint_permutations() -> None:
    """A mutation that stays inside the bound on some head is a kernel finding.
    When the joint permutations fail too, their violations are the diagnosis."""
    mutated = _result(exceed=True, heads=((9, 0),))
    assert mutated.unresponsive_heads == ((0, 1),)
    clean = {"reverse": _result(exceed=False, heads=((0, 0),))}
    message = _unresponsive("label", "key_only", mutated, clean)
    assert "b0:h1 did not respond to key_only" in message
    assert "ignores the key-value pairing" in message

    failing = {"reverse": _result(exceed=True, heads=((9, 9),))}
    message = _unresponsive("label", "key_only", mutated, failing)
    assert "joint permutations themselves fail" in message
    assert "reverse: violations=residual=0.5>0.002 at 9" in message


# ---------------------------------------------------------------------------
# Lowered arithmetic path of the unmasked specifications
# ---------------------------------------------------------------------------


@cache
def _lowered_subject(
    arch: str, case: PermutationCase, llvm_flavor: str | None = None
) -> tuple[str, object]:
    """Lower one case's dispatch-resolved spec to LLVM IR text on the CPU, for
    the host's compiler lane or for a named one."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    from kernels.gfx942.attention_dense import build_attention_dense

    assert arch == "gfx942", "the path check models the gfx942 dense body"
    spec = resolve_dense_subject(arch, case).tuning_spec.kernel_spec
    kernel = build_attention_dense(spec, arch=arch)
    return lower_kernel_to_llvm(kernel, arch=arch, llvm_flavor=llvm_flavor), spec


@pytest.mark.parametrize(
    "subject_case",
    PERMUTATION_SUBJECT_CASES,
    ids=lambda item: f"{item[0]}-{item[1].case_id}",
)
def test_lowered_unmasked_path_is_the_one_the_bound_models(
    subject_case: tuple[str, PermutationCase],
) -> None:
    """The bound is derived for one arithmetic path. Any floating-point
    instruction outside it fails here: the bound is re-derived, never widened."""
    arch, case = subject_case
    ir, spec = _lowered_subject(arch, case)
    violations, counts = classify_unmasked_path(ir, case.dtype, spec.block_n)
    assert not violations, f"{REDERIVE}: " + "; ".join(violations)
    assert counts == expected_path_counts(spec.block_n, spec.head_size)


def test_modeled_path_counts_at_the_shipped_tile() -> None:
    """A 64-key tile and 64 output columns: two lane halves of 32 keys, 32
    accumulator elements per lane, and eight products per MFMA call."""
    assert expected_path_counts(64, 64) == {
        "exp2_probability": 32,
        "exp2_alpha": 1,
        "score": 32,
        "lane_chain": 32,
        "shuffle": 1,
        "combine": 1,
        "rescale_normalizer": 1,
        "rescale_accumulator": 32,
        "cast_probability": 32,
        "output_product": 32,
        "cast_output": 32,
        "mfma": 32,
    }
    assert expected_chain_counts(64, 64) == {
        "score_chains": 2,
        "score_chain_length_8": 2,
        "value_chains": 2,
        "value_chain_length_8": 2,
        "probability_packs": 8,
    }


def _replace_once(old: str, new: str) -> Callable[[str], str]:
    def edit(ir: str) -> str:
        assert old in ir, f"edit target {old!r} not in the lowered IR"
        return ir.replace(old, new, 1)

    return edit


def _substitute_once(pattern: str, replacement: str) -> Callable[[str], str]:
    def edit(ir: str) -> str:
        edited, count = re.subn(pattern, replacement, ir, count=1)
        assert count == 1, f"edit pattern {pattern!r} not in the lowered IR"
        return edited

    return edit


def _leaves_the_loop_after_one_tile(ir: str) -> str:
    """The key-tile loop body branches to the loop exit after its first tile."""
    loop = re.search(r"br i1 %[-\w.]+, label %[-\w.]+, label (%[-\w.]+)\n", ir)
    assert loop, "no conditional branch in the lowered IR"
    return _substitute_once(
        r"br label (%for\.latch\.\d+)\n",
        r"%early = icmp eq i32 %kt, 0\n"
        rf"  br i1 %early, label {loop.group(1)}, label \1\n",
    )(ir)


@pytest.mark.parametrize(
    "edit,match",
    [
        (_replace_once("= fadd float", "= fadd fast float"), "fast-math flags"),
        (
            _substitute_once(r"(= fdiv float [^\n]+)", r"\1, !fpmath !0"),
            "!fpmath metadata",
        ),
        (
            _replace_once("sdiv i32 %seqlen_kv, 64", "sdiv i32 %seqlen_kv, 128"),
            "key-tile loop bound",
        ),
        (_leaves_the_loop_after_one_tile, "not the key-tile loop alone"),
        (
            # Every tile after the first reads the first tile's keys and values:
            # a compare that chooses an index, not a buffer extent.
            _substitute_once(
                r"(%mul_\d+) = mul nsw i32 %kt, 64\n",
                r"%later = icmp sgt i32 %kt, 0\n"
                r"  %tile = select i1 %later, i32 0, i32 %kt\n"
                r"  \1 = mul nsw i32 %tile, 64\n",
            ),
            "compare that neither ends the key-tile loop nor sizes a buffer",
        ),
        (
            # Below a million keys the slab has no records: every key tile reads
            # zeros.
            _replace_once(
                "icmp sgt i32 %seqlen_kv, 0", "icmp sgt i32 %seqlen_kv, 1000000"
            ),
            "compare that neither ends the key-tile loop nor sizes a buffer",
        ),
        (
            # The guard picks 0 records when there are keys.
            _substitute_once(
                r"select i1 (%[-\w.]+), i32 (%[-\w.]+), i32 0\n",
                r"select i1 \1, i32 0, i32 \2\n",
            ),
            "compare that neither ends the key-tile loop nor sizes a buffer",
        ),
        (
            # The guard itself is the record count: one byte when there are keys.
            _substitute_once(
                r"select i1 (%[-\w.]+), i32 %[-\w.]+, i32 0\n",
                r"zext i1 \1 to i32\n",
            ),
            "compare that neither ends the key-tile loop nor sizes a buffer",
        ),
        (
            _replace_once(f"fdiv float {_F32_ONE},", "fdiv float 0x4000000000000000,"),
            "expected one fdiv 1.0",
        ),
        (_replace_once(" to half", " to bfloat"), "cast to a type other than half"),
        (
            # The normalizer sums the cast weight instead of the uncast one.
            _substitute_once(
                r"(%fadd_\d+) = fadd float (%fadd_\d+), (%exp2f_\d+)\n"
                r"(\s+)(%cast_\d+) = fptrunc float \3 to half\n",
                r"\5 = fptrunc float \3 to half\n"
                r"\4%recast = fpext half \5 to float\n"
                r"\4\1 = fadd float \2, %recast\n",
            ),
            "unmodeled fpext",
        ),
        (
            # A score is masked after the scale.
            _substitute_once(
                r"(%fsub_\d+) = fsub float (%fmul_\d+), (%fmax_\d+)\n",
                rf"%masked = select i1 true, float \2, float {_F32_INITIAL_MAX}\n"
                r"  \1 = fsub float %masked, \3\n",
            ),
            "float select on an unmasked path",
        ),
    ],
    ids=[
        "fast-math",
        "fpmath",
        "half-the-key-tiles",
        "early-loop-exit",
        "compare-chooses-a-tile",
        "empty-slab-guard-at-a-million-keys",
        "empty-slab-guard-picks-no-records",
        "empty-slab-guard-is-the-record-count",
        "reciprocal-of-two",
        "probability-cast-type",
        "normalizer-sums-cast-weights",
        "masked-score",
    ],
)
def test_path_check_rejects_each_unmodeled_change(edit, match: str) -> None:
    ir, spec = _lowered_subject("gfx942", PERMUTATION_SQUARE_FP16)
    violations, _ = classify_unmasked_path(edit(ir), "fp16", spec.block_n)
    assert any(match in item for item in violations), violations


@pytest.mark.parametrize(
    "subject_case",
    PERMUTATION_SUBJECT_CASES,
    ids=lambda item: f"{item[0]}-{item[1].case_id}",
)
def test_lowered_mfma_operands_reach_the_stored_tensors(
    subject_case: tuple[str, PermutationCase],
) -> None:
    """The bound counts ``seqlen_k`` products per output element in chains of
    eight-product atoms, and takes each product as one cast probability times
    one value. This pins the chains and where their operands come from."""
    arch, case = subject_case
    ir, spec = _lowered_subject(arch, case)
    violations, counts = trace_mfma_operands(ir, case.dtype)
    assert not violations, f"{REDERIVE}: " + "; ".join(violations)
    fills = {name: counts.pop(name) for name in ("k_fills", "v_fills")}
    assert all(fills.values()), fills
    assert counts == expected_chain_counts(spec.block_n, spec.head_size)


def _value_atom_takes_a_loaded_vector(ir: str) -> str:
    loaded = re.search(r"(%[-\w.]+) = load <4 x half>, ptr addrspace\(1\)", ir)
    assert loaded, "no <4 x half> load from a global pointer in the lowered IR"
    return _substitute_once(
        r"(<4 x half> %vp_\d+, <4 x half> )%vp_\d+(, <16 x float> )",
        rf"\g<1>{loaded.group(1)}\2",
    )(ir)


def _slab_pointer(ir: str, tensor: str) -> str:
    """The pointer to the (batch, head) slab of ``tensor`` in the lowered IR."""
    found = re.findall(
        rf"(%[-\w.]+) = getelementptr inbounds i8, ptr addrspace\(1\) %{tensor}_ptr,",
        ir,
    )
    assert len(found) == 1, f"{len(found)} slab pointers of {tensor} in the lowered IR"
    return found[0]


def _buffers_over_slabs(**slabs: str) -> Callable[[str], str]:
    """Build the buffer resource of each tensor named as a keyword over the slab
    of the tensor it names instead: ``v="k"`` reads V from K's slab."""

    def edit(ir: str) -> str:
        moved = {_slab_pointer(ir, t): _slab_pointer(ir, s) for t, s in slabs.items()}
        replaced: list[str] = []

        def replace(match: re.Match) -> str:
            pointer = match.group(2)
            if pointer not in moved:
                return match.group(0)
            replaced.append(pointer)
            return match.group(1) + moved[pointer]

        edited = re.sub(
            r"(make\.buffer\.rsrc\.[\w.]+\(ptr addrspace\(1\) )(%[-\w.]+)", replace, ir
        )
        assert sorted(replaced) == sorted(
            moved
        ), f"buffer resources over {replaced}, expected one over each of {moved}"
        return edited

    return edit


@pytest.mark.parametrize(
    "edit,match",
    [
        (
            # The V region aliases the K region.
            lambda ir: re.sub(
                r"(getelementptr inbounds i8, ptr addrspace\(3\) @[-\w.]+, i32 )\d+",
                r"\g<1>0",
                ir,
            ),
            "K is read at LDS offsets",
        ),
        (
            # The V region is filled from K.
            _buffers_over_slabs(v="k"),
            "LDS fill from %k_ptr",
        ),
        (
            # The K region is filled from V and the V region from K.
            _buffers_over_slabs(k="v", v="k"),
            "LDS fill from %v_ptr",
        ),
        (
            # K's slab is found with V's head stride.
            _replace_once(
                "zext i32 %stride_k_head to i64", "zext i32 %stride_v_head to i64"
            ),
            "LDS fill from %k_ptr offset by %stride_v_head",
        ),
        (
            # A V tile steps from row to row by K's token stride.
            _replace_once(
                "mul nsw i32 %stride_v_token, 2", "mul nsw i32 %stride_k_token, 2"
            ),
            "LDS fill from %v_ptr offset by %stride_k_token",
        ),
        (
            # One probability enters an atom twice and its neighbour never.
            _substitute_once(
                r"(insertelement <4 x half> undef, half (%cast_\d+), i32 0\n"
                r"\s+%[-\w.]+ = insertelement <4 x half> %[-\w.]+, half )%cast_\d+"
                r"(, i32 1\n)",
                r"\1\2\3",
            ),
            "cast probabilities",
        ),
        (
            # A value chain skips its first atom.
            _substitute_once(
                r"(%acc_\d+)( = call <16 x float> @llvm\.amdgcn\.mfma[^\n]*"
                r"<16 x float> (%vp_\d+), i32 0, i32 0, i32 0\)\n(?:[^\n]*\n)*?"
                r"[^\n]*<16 x float> )\1(, i32 0, i32 0, i32 0\))",
                r"\1\2\3\4",
            ),
            "value chain",
        ),
        (
            # A score atom multiplies K by K.
            _substitute_once(
                r"(getelementptr inbounds i8, ptr addrspace\(1\) )%q_ptr", r"\1%k_ptr"
            ),
            "does not read Q from q_ptr",
        ),
        (
            # A Q row is found with O's token stride.
            _replace_once(", %stride_q_token\n", ", %stride_o_token\n"),
            "does not read Q from q_ptr but %q_ptr offset by %stride_o_token",
        ),
        (
            # A value atom multiplies V by a Q vector: its second operand is a
            # load, not a pack of cast probabilities.
            _value_atom_takes_a_loaded_vector,
            "not four cast probabilities",
        ),
        (
            # Slot 0 of a pack is written twice. The later write wins, so the
            # first probability never enters the atom.
            _substitute_once(
                r"(%vpk\.\d+)( = insertelement <4 x half> undef, half %cast_\d+, "
                r"i32 0\n)(\s+)(%vpk\.\d+ = insertelement <4 x half> )\1"
                r"(, half (%cast_\d+), i32 1\n)",
                r"\1\2\3%rewritten = insertelement <4 x half> \1, half \6, i32 0\n"
                r"\3\4%rewritten\5",
            ),
            "not four cast probabilities",
        ),
        (
            # A pack restarts from undef at slot 1, so slot 0 is never written.
            _substitute_once(
                r"(insertelement <4 x half> undef, half %cast_\d+, i32 0\n"
                r"\s+%vpk\.\d+ = insertelement <4 x half> )%vpk\.\d+"
                r"(, half %cast_\d+, i32 1\n)",
                r"\1undef\2",
            ),
            "not four cast probabilities",
        ),
    ],
    ids=[
        "value-region-aliases-keys",
        "values-filled-from-keys",
        "keys-and-values-swapped",
        "key-slab-at-a-value-stride",
        "value-rows-at-the-key-stride",
        "probability-used-twice",
        "value-chain-skips-an-atom",
        "score-reads-keys-twice",
        "query-row-at-the-output-stride",
        "pack-is-not-an-insert-chain",
        "pack-slot-written-twice",
        "pack-slot-never-written",
    ],
)
def test_operand_trace_rejects_each_misrouted_operand(edit, match: str) -> None:
    ir, _ = _lowered_subject("gfx942", PERMUTATION_SQUARE_FP16)
    violations, _ = trace_mfma_operands(edit(ir), "fp16")
    assert any(match in item for item in violations), violations


# ---------------------------------------------------------------------------
# Artifact under test: tile count and floating-point mode
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "subject_case",
    PERMUTATION_SUBJECT_CASES,
    ids=lambda item: f"{item[0]}-{item[1].case_id}",
)
def test_key_tile_count_is_read_from_the_lowered_kernel(
    subject_case: tuple[str, PermutationCase],
) -> None:
    """The bound's tile count comes from the kernel a launch compiles, after the
    whole path check: the GPU lane calls this on the artifact before launching."""
    arch, case = subject_case
    ir, spec = _lowered_subject(arch, case)
    shape = {"block_n": spec.block_n, "head_size": spec.head_size}
    assert not unmasked_path_violations(ir, case.dtype, **shape)
    tiles = verified_key_tiles(ir, case.dtype, seqlen_k=case.seqlen_k, **shape)
    assert tiles == case.seqlen_k // spec.block_n
    assert tiles == resolve_dense_subject(arch, case).key_tiles(case.seqlen_k)

    # A kernel that visits half of the tiles, or a key count that is not whole
    # tiles, has no verified count: the caller must not launch.
    halved = ir.replace(
        f"sdiv i32 %seqlen_kv, {spec.block_n}",
        f"sdiv i32 %seqlen_kv, {2 * spec.block_n}",
        1,
    )
    assert halved != ir
    with pytest.raises(AssertionError, match="key-tile loop bound"):
        verified_key_tiles(halved, case.dtype, seqlen_k=case.seqlen_k, **shape)
    with pytest.raises(AssertionError, match="are not whole tiles"):
        verified_key_tiles(ir, case.dtype, seqlen_k=case.seqlen_k + 8, **shape)
    # The structure is part of the path: another tile size is another kernel.
    with pytest.raises(AssertionError, match="counts"):
        verified_key_tiles(
            ir,
            case.dtype,
            seqlen_k=case.seqlen_k,
            block_n=spec.block_n,
            head_size=2 * spec.head_size,
        )


@pytest.mark.parametrize("llvm_flavor", LLVM_FLAVORS)
@pytest.mark.parametrize(
    "subject_case",
    PERMUTATION_SUBJECT_CASES,
    ids=lambda item: f"{item[0]}-{item[1].case_id}",
)
def test_path_checks_read_every_compiler_lane(
    subject_case: tuple[str, PermutationCase], llvm_flavor: str
) -> None:
    """The IR text differs between compiler lanes, in intrinsic suffixes and
    operand types; the modeled path does not. The GPU lane applies the checks
    to whatever its compiler lane lowers, so they must read all of them."""
    arch, case = subject_case
    ir, spec = _lowered_subject(arch, case, llvm_flavor)
    assert not unmasked_path_violations(
        ir, case.dtype, block_n=spec.block_n, head_size=spec.head_size
    )


# compute_pgm_rsrc1 with both rounding fields nearest-even and both subnormal
# fields "flush none", as the shipped dense kernels are compiled.
_MODELED_MODE = 0x00AF0310


def _code_object(name: str, word: int) -> bytes:
    """A minimal ELF64 object with one 64-byte kernel descriptor ``<name>.kd``
    whose ``compute_pgm_rsrc1`` is ``word``."""
    strings = b"\0" + f"{name}.kd".encode() + b"\0"
    descriptor = bytes(48) + struct.pack("<I", word) + bytes(12)
    symbols = bytes(24) + struct.pack("<IBBHQQ", 1, 0x11, 0, 1, 0x1000, 64)
    data_at = 64
    symbols_at = data_at + len(descriptor)
    strings_at = symbols_at + len(symbols)

    def section(kind: int, address: int, offset: int, size: int, link=0, entry=0):
        return struct.pack(
            "<IIQQQQIIQQ", 0, kind, 0, address, offset, size, link, 0, 1, entry
        )

    sections = (
        bytes(64)
        + section(1, 0x1000, data_at, len(descriptor))
        + section(2, 0, symbols_at, len(symbols), link=3, entry=24)
        + section(3, 0, strings_at, len(strings))
    )
    header = bytearray(64)
    header[:6] = b"\x7fELF\x02\x01"
    struct.pack_into("<Q", header, 0x28, strings_at + len(strings))
    struct.pack_into("<HH", header, 0x3A, 64, 4)
    return bytes(header) + descriptor + symbols + strings + sections


def test_fp_mode_is_read_from_the_kernel_descriptor() -> None:
    """The bound assumes round-to-nearest-even with subnormals kept, for FP32
    and for the 16-bit conversions. The mode is a property of the code object."""
    modeled = _code_object("kernel", _MODELED_MODE)
    assert kernel_descriptor_words(modeled) == {"kernel.kd": _MODELED_MODE}
    assert not fp_mode_violations(modeled, "kernel")

    toward_zero = _code_object("kernel", _MODELED_MODE | (3 << 12))
    assert fp_mode_violations(toward_zero, "kernel") == [
        "float_round_mode_32=3, expected 0 (compute_pgm_rsrc1=0x00af3310)"
    ]
    flushing = _code_object("kernel", _MODELED_MODE & ~(0xF << 16))
    assert [item.split("=")[0] for item in fp_mode_violations(flushing, "kernel")] == [
        "float_denorm_mode_32",
        "float_denorm_mode_16_64",
    ]
    half_rounding = _code_object("kernel", _MODELED_MODE | (1 << 14))
    assert len(fp_mode_violations(half_rounding, "kernel")) == 1

    assert fp_mode_violations(modeled, "other") == [
        "no kernel descriptor other.kd in the code object"
    ]
    with pytest.raises(ValueError, match="ELF64"):
        kernel_descriptor_words(b"not a code object")


def test_compiled_subject_must_be_the_resolved_kernel(monkeypatch) -> None:
    """The artifact the lane checks carries the name of the kernel dispatch
    resolved; any other artifact is refused before it is read."""
    import rocke.helpers.compile as compile_module

    arch, case = PERMUTATION_SUBJECT_CASES[0]
    subject = resolve_dense_subject(arch, case)
    resolved_name = subject.tuning_spec.kernel_spec.kernel_name()

    def compile_as(kernel_name: str):
        monkeypatch.setattr(
            compile_module,
            "compile_kernel",
            lambda kernel, **options: SimpleNamespace(kernel_name=kernel_name),
        )
        return compile_dense_subject(arch, subject)

    assert compile_as(resolved_name).kernel_name == resolved_name
    with pytest.raises(AssertionError, match="compiled 'another_kernel', expected"):
        compile_as("another_kernel")


def _compile_calls(path: Path, function: str) -> list[str]:
    """Source of every ``compile_kernel`` call in one module-level function."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    (definition,) = (
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == function
    )
    return [
        ast.unparse(node)
        for node in ast.walk(definition)
        if isinstance(node, ast.Call) and _dotted_name(node.func) == "compile_kernel"
    ]


@pytest.mark.parametrize("arch", sorted(DENSE_SUBJECTS))
def test_subject_compile_call_is_the_launchers(arch: str) -> None:
    """``compile_dense_subject`` repeats the compile call of the launcher whose
    kernel it checks. If one of the two changed alone, the lane would check one
    artifact and launch another, and nothing else would fail."""
    adapter = _compile_calls(
        Path(__file__).with_name("_dense_subject.py"), "compile_dense_subject"
    )
    runner = importlib.util.find_spec(DENSE_SUBJECTS[arch].runner_module)
    launcher = _compile_calls(Path(runner.origin), "run_attention_dense_torch")
    assert len(adapter) == 1 and len(launcher) == 1, (adapter, launcher)
    assert (
        adapter[0].replace("runner.build_attention_dense(", "build_attention_dense(")
        == launcher[0]
    )


# ---------------------------------------------------------------------------
# Subject scope
# ---------------------------------------------------------------------------


def _unmasked_tuning_spec(**overrides):
    return _fake_tuning_spec(**{"causal": False, "sliding_window": 0, **overrides})


def test_subject_accepts_only_an_unmasked_spec_for_an_unmasked_case() -> None:
    case = PERMUTATION_SQUARE_FP16
    _verify_resolved_spec("gfx942", case, _unmasked_tuning_spec())
    with pytest.raises(AssertionError, match="causal=True"):
        _verify_resolved_spec("gfx942", case, _unmasked_tuning_spec(causal=True))
    with pytest.raises(AssertionError, match="sliding_window=64"):
        _verify_resolved_spec("gfx942", case, _unmasked_tuning_spec(sliding_window=64))
    for name, value, match in (
        ("kv_segments", 2, "single-pass"),
        ("ragged", True, "ragged"),
        ("use_sinks", True, "sinks"),
        ("emit_lse", True, "LSE"),
        ("paged", True, "non-paged"),
    ):
        with pytest.raises(AssertionError, match=match):
            _verify_resolved_spec(
                "gfx942", case, _unmasked_tuning_spec(**{name: value})
            )


class _BottomRightCase(PermutationCase):
    """A case of some other lane, with a mask the adapter cannot dispatch."""

    @property
    def mask(self) -> str:
        return "bottom_right"


def test_subject_refuses_a_case_mask_it_cannot_dispatch() -> None:
    case = _BottomRightCase(1, 256, 256, 8, 2, 64, "fp16")
    case.require_scope()
    for entry in (_validate_supported_case, resolve_dense_subject):
        with pytest.raises(ValueError, match="case mask must be one of"):
            entry("gfx942", case)


@pytest.mark.parametrize(
    "subject_case",
    PERMUTATION_SUBJECT_CASES,
    ids=lambda item: f"{item[0]}-{item[1].case_id}",
)
def test_subject_resolves_the_shipped_unmasked_spec(
    subject_case: tuple[str, PermutationCase],
) -> None:
    arch, case = subject_case
    subject = resolve_dense_subject(arch, case)
    assert (subject.arch, subject.case_id) == (arch, case.case_id)
    assert subject.candidate_name == DENSE_SUBJECTS[arch].candidate_name
    spec = subject.tuning_spec.kernel_spec
    assert spec.causal is False and spec.sliding_window == 0
    # The bound is evaluated at the tile count dispatch resolves, whatever it is.
    tiles = subject.key_tiles(case.seqlen_k)
    assert tiles == -(-case.seqlen_k // spec.block_n)
    q, k, v = permutation_inputs(case)
    bound = permutation_case_bound(
        case, q, k, v, key_tiles=tiles, scale=softmax_scale(case)
    )
    assert isinstance(bound, PermutationBound) and bound.key_tiles == tiles


def test_permutation_matrix_runs_every_quick_case_on_a_known_subject() -> None:
    assert len(set(PERMUTATION_SUBJECT_CASES)) == len(PERMUTATION_SUBJECT_CASES)
    assert {arch for arch, _ in PERMUTATION_SUBJECT_CASES} <= set(DENSE_SUBJECTS)
    on_gfx942 = [case for arch, case in PERMUTATION_SUBJECT_CASES if arch == "gfx942"]
    assert on_gfx942 == list(PERMUTATION_QUICK_CASES)
    assert {case.dtype for case in PERMUTATION_QUICK_CASES} == {"fp16", "bf16"}
