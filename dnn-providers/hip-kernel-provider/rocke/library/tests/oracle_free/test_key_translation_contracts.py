# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""CPU-only contracts for the key-translation fixture, level structure,
analyzers, and lowered-IR path checks."""

from __future__ import annotations

import hashlib
import re
from dataclasses import replace
from fractions import Fraction
from functools import cache

import numpy as np
import pytest

from ._analytical import _ordered_array, decode_bits, encode_bits
from ._key_translation import (
    _FP32_UNIT,
    CONSTRUCTION_DIM,
    KEY_TRANSLATION_QUICK_CASES,
    KEY_TRANSLATION_SQUARE_BF16,
    KEY_TRANSLATION_SQUARE_FP16,
    LATTICE_SUM_LIMIT,
    LEVEL_GUARD,
    SWEEP_FACTORS,
    Baseline,
    Control,
    KeyTranslationCase,
    RowVerdict,
    Translation,
    aligned_positions,
    analyze_control,
    analyze_sweep,
    baseline_key_numerators,
    baseline_levels,
    certify_score_lattice,
    classify_rows,
    compare_bits,
    contracted_levels,
    control_forward_error,
    control_key_numerators,
    control_levels,
    designate_control,
    extreme_translation,
    flat_spectrum,
    format_bit_comparison,
    format_control_result,
    format_sweep_result,
    forward_error,
    key_scale_exponents,
    keys_from_numerators,
    largest_logit,
    mixed_gap_translation,
    per_run_error,
    queries,
    query_scale_exponents,
    require_level_guard,
    score_gaps,
    score_scale_constant,
    sweep_ceiling,
    sweep_ceiling_rows,
    sweep_translation,
    translated_key_numerators,
    translated_levels,
    unit_gap_signs,
    unit_gap_translation,
    value_ranges,
    values,
    walsh,
)
from ._permutation import _float_not_below, _hash64, permutation_bound

_SCALE = 0.125
# Key tiles one query row of the quick cases visits in the gfx942 dense kernel.
_KEY_TILES = 4
# Residues ``x`` whose one-gap translation moves the row down: bit ``x`` set.
_UNIT_GAP_NEGATIVE = 0x0397E401D0588DE2
# A small shape for the scalar specifications of the analyzers.
_SMALL = KeyTranslationCase(1, 4, 4, 4, 2, 64, "fp16")


def _case_id(case: KeyTranslationCase) -> str:
    return case.case_id


def _translations() -> tuple[Translation, ...]:
    return (
        extreme_translation(),
        unit_gap_translation(),
        mixed_gap_translation(),
        *(sweep_translation(factor) for factor in SWEEP_FACTORS),
    )


def _launches(
    position_q: np.ndarray, position_k: np.ndarray
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Key numerators and closed-form levels of every launch of the lane."""
    launches = {
        baseline.value: (
            baseline_key_numerators(position_k, baseline),
            baseline_levels(position_q, position_k, baseline),
        )
        for baseline in Baseline
    }
    for translation in _translations():
        launches[translation.name] = (
            translated_key_numerators(position_k, translation),
            translated_levels(position_q, position_k, translation),
        )
    for control in Control:
        launches[control.value] = (
            control_key_numerators(position_k, control),
            control_levels(position_q, position_k, control),
        )
    return launches


def _digest(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


def test_walsh_vectors_are_orthogonal_and_the_flat_vector_has_a_flat_spectrum() -> None:
    matrix, flat = walsh(), flat_spectrum()
    assert matrix.shape == (CONSTRUCTION_DIM, CONSTRUCTION_DIM)
    assert set(np.unique(matrix)) == {-1, 1}
    assert np.array_equal(matrix, matrix.T)
    assert np.array_equal(matrix @ matrix.T, 64 * np.eye(64, dtype=np.int64))
    assert np.array_equal(matrix @ flat, 8 * flat)
    assert int(np.count_nonzero(flat > 0)) == 36
    assert int(np.count_nonzero(flat < 0)) == 28
    assert not matrix.flags.writeable and not flat.flags.writeable


def test_quick_case_head_scales_and_gaps() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    assert query_scale_exponents(case) == (-1, -2, -3, -4, -1, -2, -3, -4)
    assert key_scale_exponents(case) == (0, 1)
    assert score_gaps(case) == tuple(Fraction(g) for g in (32, 16, 8, 4, 64, 32, 16, 8))


def test_score_scale_constant_is_the_fp32_product_the_subject_forms() -> None:
    sigma = score_scale_constant(_SCALE)
    stored = np.float32(float(sigma))
    assert Fraction(float(stored)) == sigma
    assert int(stored.view(np.uint32)) == 0x3E38AA3B
    # A power-of-two launch scale leaves the significand of RN(log2 e).
    assert sigma * 8 == Fraction(float(np.float32(1.4426950408889634)))
    for scale in (0.0, -1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="scale must be positive and finite"):
            score_scale_constant(scale)


def test_unit_gap_signs_are_pinned_and_cover_both_parities() -> None:
    signs = unit_gap_signs()
    assert set(np.unique(signs)) == {-1, 1}
    mask = sum(1 << residue for residue in range(64) if signs[residue] < 0)
    assert mask == _UNIT_GAP_NEGATIVE
    classes = {(residue & 1, int(sign)) for residue, sign in enumerate(signs)}
    assert classes == {(0, -1), (0, 1), (1, -1), (1, 1)}
    # With the flat-spectrum signs the one-gap translation would be sweep_8.
    flat = flat_spectrum()
    assert not np.array_equal(signs, flat) and not np.array_equal(signs, -flat)
    assert unit_gap_translation().coefficients != sweep_translation(8).coefficients


def test_translations_shift_each_row_by_the_documented_amount() -> None:
    flat = flat_spectrum()
    residue = np.arange(64)
    assert extreme_translation().baseline is Baseline.ZERO
    assert np.array_equal(extreme_translation().row_shifts, 4096 * flat)
    assert unit_gap_translation().baseline is Baseline.WALSH
    assert np.array_equal(unit_gap_translation().row_shifts, 8 * unit_gap_signs())
    mixed = np.array(mixed_gap_translation().row_shifts)
    assert np.array_equal(np.abs(mixed), np.where((residue >> 1) & 1, 16, 4))
    assert np.all(mixed[residue % 2 == 0] < 0) and np.all(mixed[residue % 2 == 1] > 0)
    for factor in SWEEP_FACTORS:
        translation = sweep_translation(factor)
        assert translation.name == f"sweep_{factor}"
        assert translation.baseline is Baseline.WALSH
        assert np.array_equal(translation.row_shifts, factor * flat)


def test_translation_refuses_what_is_not_a_common_lattice_shift() -> None:
    with pytest.raises(ValueError, match="64 coefficients"):
        Translation("short", Baseline.WALSH, (0,) * 63)
    with pytest.raises(ValueError, match="must be integers"):
        Translation("fractional", Baseline.WALSH, (0.5,) + (0,) * 63)
    with pytest.raises(ValueError, match="not a whole number of eighths"):
        Translation("off_grid", Baseline.WALSH, (1,) + (0,) * 63)
    with pytest.raises(ValueError, match="sweep factor must be one of"):
        sweep_translation(3)


def test_key_numerators_stay_inside_the_derived_bounds() -> None:
    """In halves of the KV scale: at most 2 * 65 for one gap, 162 for the mixed
    gaps and 2 * 129 across the sweep."""
    _, position_k = aligned_positions(KEY_TRANSLATION_SQUARE_FP16)

    def largest(translation: Translation) -> int:
        return int(np.abs(translated_key_numerators(position_k, translation)).max())

    assert largest(unit_gap_translation()) == 42 <= 2 * 65
    assert largest(mixed_gap_translation()) == 158 <= 162
    assert max(largest(sweep_translation(f)) for f in SWEEP_FACTORS) == 258 == 2 * 129
    assert largest(extreme_translation()) == 1 << 13


def _shifted_positions() -> tuple[np.ndarray, np.ndarray]:
    """Two batch rows with unequal, nonzero sequence offsets."""
    return (
        np.stack([np.arange(96) + 37, np.arange(96) + 130]),
        np.stack([np.arange(80) + 5, np.arange(80) + 191]),
    )


@pytest.mark.parametrize(
    "positions",
    [aligned_positions(KEY_TRANSLATION_SQUARE_FP16), _shifted_positions()],
    ids=["aligned", "shifted"],
)
def test_closed_form_levels_equal_the_integer_contraction(positions) -> None:
    """The level a verdict is drawn from is the raw score of the stored keys,
    for every launch and for positions that are not local indices."""
    position_q, position_k = positions
    for name, (numerators, levels) in _launches(position_q, position_k).items():
        assert np.array_equal(contracted_levels(position_q, numerators), levels), name


def test_levels_follow_absolute_positions_not_local_indices() -> None:
    position_k = np.array([[0, 1, 64, 65]])
    walsh_levels = baseline_levels(np.array([[64, 65]]), position_k, Baseline.WALSH)
    assert walsh_levels.tolist() == [[[8, 0, 8, 0], [0, -8, 0, -8]]]
    assert not np.any(baseline_levels(np.array([[64]]), position_k, Baseline.ZERO))
    flat = flat_spectrum()
    alternating = control_levels(np.array([[3]]), position_k, Control.ALTERNATING_SIGN)
    assert alternating.tolist() == [[[4096 * s * int(flat[3]) for s in (1, -1, 1, -1)]]]
    gated = control_levels(
        np.array([[3]]), np.array([[0, 2, 3, 4]]), Control.BIT_ONE_GATE
    )
    assert gated.tolist() == [[[4096 * b * int(flat[3]) for b in (0, 1, 1, 0)]]]


def test_position_arguments_are_validated() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    position_q, position_k = aligned_positions(case)
    with pytest.raises(ValueError, match=r"must be a \[B, S\] integer array"):
        baseline_levels(position_q.astype(np.float64), position_k, Baseline.WALSH)
    with pytest.raises(ValueError, match="non-negative absolute positions"):
        baseline_levels(position_q - 1, position_k, Baseline.WALSH)
    with pytest.raises(ValueError, match="share the batch dimension"):
        baseline_levels(position_q, np.tile(position_k, (2, 1)), Baseline.WALSH)
    with pytest.raises(ValueError, match="share the batch dimension"):
        control_levels(position_q, np.tile(position_k, (2, 1)), Control.BIT_ONE_GATE)
    with pytest.raises(ValueError, match="position_q shape"):
        queries(case, position_q[:, :-1])
    with pytest.raises(ValueError, match="position_k shape"):
        values(case, position_k[:, :-1])
    with pytest.raises(ValueError, match="do not match the query positions"):
        contracted_levels(position_q, np.zeros((2, 4, 64), dtype=np.int64))
    with pytest.raises(ValueError, match="not a whole number of eighths"):
        contracted_levels(position_q, np.eye(64, dtype=np.int64)[None, :4])


# ---------------------------------------------------------------------------
# Row classes
# ---------------------------------------------------------------------------


def _classes(
    translation: Translation, legal: np.ndarray | None = None, size: int = 256
):
    position = np.arange(size, dtype=np.int64)[None, :]
    return classify_rows(
        baseline_levels(position, position, translation.baseline),
        translated_levels(position, position, translation),
        legal,
    )


def test_exact_translations_hold_every_row_to_bit_equality() -> None:
    extreme = _classes(extreme_translation())
    assert extreme.counts() == {
        "one_level": 256,
        "dyadic": 0,
        "ceiling": 0,
        "two_level": 0,
    }
    for translation in (unit_gap_translation(), mixed_gap_translation()):
        classes = _classes(translation)
        assert classes.counts() == {
            "one_level": 0,
            "dyadic": 256,
            "ceiling": 0,
            "two_level": 256,
        }
        assert np.all(classes.exact) and np.all(classes.of(RowVerdict.DYADIC))


def test_translated_level_pairs_are_the_five_dyadic_pairs() -> None:
    position = np.arange(256, dtype=np.int64)[None, :]

    def pairs(translation: Translation) -> set[tuple[int, ...]]:
        levels = translated_levels(position, position, translation)[0]
        return {tuple(sorted(set(row.tolist()))) for row in levels}

    assert pairs(unit_gap_translation()) == {(8, 16), (-8, 0), (0, 8), (-16, -8)}
    assert pairs(mixed_gap_translation()) == {(-16, -8), (-4, 4), (8, 16)}
    assert pairs(extreme_translation()) == {(4096,), (-4096,)}
    assert pairs(sweep_translation(128)) == {
        (120, 128),
        (128, 136),
        (-136, -128),
        (-128, -120),
    }


def test_sweep_rows_are_exact_only_where_their_levels_are_dyadic() -> None:
    """All of sweep_8 is the one-gap structure. In sweep_4 and sweep_16 the rows
    with ``(-1)**q u_x == -1`` land on ``(-g/2, g/2)``, ``(-2g, -g)`` or
    ``(g, 2g)``. Every other sweep row has a level that is not a power of two."""
    query = np.arange(256)
    dyadic_rows = (1 - 2 * (query & 1)) * flat_spectrum()[query % 64] == -1
    assert int(np.count_nonzero(dyadic_rows)) == 112
    for factor in SWEEP_FACTORS:
        classes = _classes(sweep_translation(factor))
        assert np.all(classes.two_level) and not np.any(classes.one_level)
        if factor == 8:
            assert np.all(classes.dyadic)
        elif factor in (4, 16):
            assert np.array_equal(classes.dyadic[0], dyadic_rows)
            assert np.array_equal(classes.ceiling[0], ~dyadic_rows)
        else:
            assert np.all(classes.ceiling)


def test_row_classes_follow_the_legal_keys() -> None:
    """A row is two-level only when its legal set holds the congruent key and
    another residue; the classifier must say so instead of assuming it."""
    size = 128
    key = np.arange(size)[None, None, :]
    query = np.arange(size)[None, :, None]
    inclusive = key <= query
    classes = _classes(unit_gap_translation(), inclusive, size)
    assert classes.one_level[0, 0] and not classes.two_level[0, 0]
    assert np.all(classes.dyadic[0, 1:]) and np.all(classes.two_level[0, 1:])

    # Keys strictly before the query (row 0 keeps key 0): the congruent key is
    # legal only from row 64 on.
    before = (key < query) | ((query == 0) & (key == 0))
    classes = _classes(unit_gap_translation(), before, size)
    assert np.all(classes.one_level[0, 1:64]) and not np.any(classes.two_level[0, 1:64])
    assert np.all(classes.two_level[0, 64:]) and np.all(classes.dyadic[0, 64:])

    # A level that is not dyadic at an illegal key does not count.
    base = np.zeros((1, 1, 3), dtype=np.int64)
    other = np.array([[[8, 16, 24]]])
    assert classify_rows(base, other).ceiling[0, 0]
    legal = np.array([[[True, True, False]]])
    assert classify_rows(base, other, legal).dyadic[0, 0]


def test_classify_rows_refuses_what_it_cannot_classify() -> None:
    levels = np.zeros((1, 2, 4), dtype=np.int64)
    with pytest.raises(ValueError, match="a row has no legal key"):
        classify_rows(levels, levels, np.zeros((1, 2, 4), dtype=bool))
    with pytest.raises(ValueError, match="legal must be a boolean array"):
        classify_rows(levels, levels, np.ones((1, 2, 4), dtype=np.int64))
    with pytest.raises(ValueError, match="legal must be a boolean array"):
        classify_rows(levels, levels, np.ones((1, 2, 3), dtype=bool))
    with pytest.raises(ValueError, match="two \\[B, Sq, Sk\\] arrays of one shape"):
        classify_rows(levels, levels[:, :1])
    with pytest.raises(ValueError, match="integer counts of eighths"):
        classify_rows(levels, levels.astype(np.float64))


# ---------------------------------------------------------------------------
# Stored tensors
# ---------------------------------------------------------------------------

_KEY_DIGESTS = {
    "zero": "fa43239bcee7b97c",
    "walsh": "f969d0b8750c358d",
    "extreme": "06b50cfdcb03ee51",
    "unit_gaps": "c3742a8c1eff8230",
    "mixed_gaps": "ddd8334ffcd7d980",
    "sweep_1": "c81af8163da68e15",
    "sweep_2": "2e63fe661ad1336b",
    "sweep_4": "38c0373352746503",
    "sweep_8": "29cb58b8850fa82c",
    "sweep_16": "909f49c9e46164ac",
    "sweep_32": "53b407584708e085",
    "sweep_64": "d8420667f9977b7b",
    "sweep_128": "5b4ed6a9181acf71",
    "alternating_sign": "221c90549caa2d37",
    "bit_one_gate": "5490985bbdfe6dc4",
}
# Largest summed product magnitude of one key, in quanta, per launch.
_LATTICE_SUMS = {
    "zero": 0,
    "walsh": 128,
    "extreme": 1 << 19,
    "unit_gaps": 864,
    "mixed_gaps": 380,
    "sweep_1": 144,
    "sweep_2": 272,
    "sweep_4": 528,
    "sweep_8": 1040,
    "sweep_16": 2064,
    "sweep_32": 4112,
    "sweep_64": 8208,
    "sweep_128": 16400,
    "alternating_sign": 1 << 19,
    "bit_one_gate": 1 << 19,
}


@pytest.mark.parametrize("case", KEY_TRANSLATION_QUICK_CASES, ids=_case_id)
def test_fixture_is_stored_exactly_and_stays_pinned(case: KeyTranslationCase) -> None:
    """Every tensor of every launch encodes without rounding in the subject
    dtype, does not depend on it, and is on the exact-score lattice."""
    position_q, position_k = aligned_positions(case)
    q = queries(case, position_q)
    v = values(case, position_k)
    assert (_digest(q), _digest(v)) == ("2beaf3eb81d72685", "30c664e5e0ba780d")
    for tensor in (q, v):
        bits = encode_bits(tensor, case.dtype)
        assert np.array_equal(decode_bits(bits, case.dtype), tensor.astype(np.float64))
    launches = _launches(position_q, position_k)
    assert set(launches) == set(_KEY_DIGESTS) == set(_LATTICE_SUMS)
    for name, (numerators, _levels) in launches.items():
        k = keys_from_numerators(case, numerators)
        assert _digest(k) == _KEY_DIGESTS[name], name
        bits = encode_bits(k, case.dtype)
        assert np.array_equal(decode_bits(bits, case.dtype), k.astype(np.float64))
        assert certify_score_lattice(case, q, k) == _LATTICE_SUMS[name], name
    assert max(_LATTICE_SUMS.values()) * 32 == LATTICE_SUM_LIMIT


def test_queries_and_values_have_the_constructed_structure() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    position_q, position_k = aligned_positions(case)
    q = queries(case, position_q)
    alpha = np.ldexp(1.0, np.array(query_scale_exponents(case)))
    assert np.array_equal(np.abs(q), np.broadcast_to(alpha[:, None], q.shape))
    assert np.array_equal(np.sign(q[0, :, 3, :]), walsh()[position_q[0] % 64])
    v = values(case, position_k)
    assert np.array_equal(v[:, :, 0, :], v[:, :, 1, :])
    assert np.array_equal(v[0, :, 0, 0], position_k[0] % 2 == 0)
    assert np.array_equal(v[0, :, 0, 1], (position_k[0] >> 1) & 1)
    assert np.array_equal(v[0, :, 0, 2:], walsh()[position_k[0] % 64][:, 2:])
    ranges = value_ranges(case, v)
    assert ranges.shape == (case.nhead_q, case.head_dim)
    assert np.all(ranges[:, :2] == 1.0) and np.all(ranges[:, 2:] == 2.0)
    with pytest.raises(ValueError, match="V must be a finite array"):
        value_ranges(case, v[:, :-1])


def test_a_translation_the_dtype_cannot_store_is_refused_by_the_encoder() -> None:
    """Numerators of 4 * 511 need nine significant bits and 4 * 4095 twelve."""
    case = KEY_TRANSLATION_SQUARE_FP16
    _, position_k = aligned_positions(case)
    flat = flat_spectrum()

    def keys(scale: int) -> np.ndarray:
        translation = Translation(
            "too_fine", Baseline.WALSH, tuple(int(item) for item in scale * flat)
        )
        return keys_from_numerators(
            case, translated_key_numerators(position_k, translation)
        )

    encode_bits(keys(2046), "fp16")
    with pytest.raises(ValueError, match="not exactly representable in bf16"):
        encode_bits(keys(2046), "bf16")
    with pytest.raises(ValueError, match="not exactly representable in fp16"):
        encode_bits(keys(16382), "fp16")


def test_keys_from_numerators_validates_its_input() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    with pytest.raises(ValueError, match="integer array of shape"):
        keys_from_numerators(case, np.zeros((1, 256, 64)))
    with pytest.raises(ValueError, match="integer array of shape"):
        keys_from_numerators(case, np.zeros((1, 255, 64), dtype=np.int64))
    with pytest.raises(ValueError, match="not exact in FP32"):
        keys_from_numerators(case, np.full((1, 256, 64), 1 << 24, dtype=np.int64))


def test_score_lattice_refuses_what_it_cannot_certify() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    position_q, position_k = aligned_positions(case)
    q = queries(case, position_q)
    k = keys_from_numerators(case, baseline_key_numerators(position_k, Baseline.WALSH))

    doubled = q.copy()
    doubled[0, 5, 2, 7] *= 2
    with pytest.raises(ValueError, match="a Q element is not \\+-alpha_h"):
        certify_score_lattice(case, doubled, k)
    off = k.copy()
    off[0, 9, 0, 3] += 0.25
    with pytest.raises(ValueError, match="not a multiple of beta_j / 2"):
        certify_score_lattice(case, q, off)
    # Half of beta_1 is a lattice point of KV head 1 but not of KV head 0.
    shifted = k.copy()
    shifted[0, 9, 1, 3] += 1.0
    certify_score_lattice(case, q, shifted)
    for bad in (np.nan, np.inf):
        broken = k.copy()
        broken[0, 0, 0, 0] = bad
        with pytest.raises(ValueError, match="Q or K is not finite"):
            certify_score_lattice(case, q, broken)
    with pytest.raises(ValueError, match="Q and K shapes"):
        certify_score_lattice(case, q, k[:, :-1])
    large = np.full(case.key_shape, 2.0**18, dtype=np.float32)
    with pytest.raises(ValueError, match="beyond 16777216"):
        certify_score_lattice(case, q, large)
    at_limit = np.full(case.key_shape, 2.0**17, dtype=np.float32)
    assert certify_score_lattice(case, q, at_limit) == LATTICE_SUM_LIMIT


# ---------------------------------------------------------------------------
# Level guard and scope
# ---------------------------------------------------------------------------


def test_every_launch_stays_inside_the_level_guard() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    position_q, position_k = aligned_positions(case)
    largest = {
        name: require_level_guard(case, levels, _SCALE)
        for name, (_numerators, levels) in _launches(position_q, position_k).items()
    }
    assert largest["zero"] == 0.0
    assert max(largest.values()) == largest["extreme"] == largest["alternating_sign"]
    assert 5909.27 < largest["extreme"] < 5909.29 < LEVEL_GUARD
    assert 196.20 < largest["sweep_128"] < 196.21


def test_largest_logit_is_not_below_its_rational_value() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    for count in (1, 7, 136, 4096):
        levels = np.array([[[0, -count]]])
        exact = score_scale_constant(_SCALE) * count * 64 / 8 * (1 + _FP32_UNIT)
        found = largest_logit(case, levels, _SCALE)
        assert exact <= Fraction(found) < exact * (1 + Fraction(1, 1 << 50))
    with pytest.raises(ValueError, match="non-empty integer array"):
        largest_logit(case, np.zeros((1, 1, 1)), _SCALE)
    with pytest.raises(ValueError, match="non-empty integer array"):
        largest_logit(case, np.zeros((1, 0, 1), dtype=np.int64), _SCALE)


def test_level_guard_refuses_a_launch_near_the_sentinel() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    with pytest.raises(ValueError, match="beyond the level guard 8192"):
        require_level_guard(case, np.array([[[8192]]]), _SCALE)
    # The same levels pass at a smaller launch scale.
    assert require_level_guard(case, np.array([[[8192]]]), _SCALE / 2) < LEVEL_GUARD


def test_case_scope_refuses_what_the_construction_does_not_cover() -> None:
    for case in KEY_TRANSLATION_QUICK_CASES:
        case.require_scope()
    with pytest.raises(ValueError, match="proven for head_dim 64 only"):
        replace(KEY_TRANSLATION_SQUARE_FP16, head_dim=128).require_scope()
    # Four KV heads: beta reaches 8 and the extreme translation 2**9 * 256.
    wide = KeyTranslationCase(1, 256, 256, 16, 4, 64, "fp16")
    assert max(score_gaps(wide)) == 256
    with pytest.raises(ValueError, match="beyond the level guard"):
        wide.require_scope()
    with pytest.raises(ValueError, match="beyond the level guard"):
        queries(wide, aligned_positions(wide)[0])


@pytest.mark.parametrize(
    "override,match",
    [
        ({"batch": 0}, "batch must be positive"),
        ({"seqlen_q": -1}, "seqlen_q must be positive"),
        ({"seqlen_k": 0}, "seqlen_k must be positive"),
        ({"head_dim": 0}, "head_dim must be positive"),
        ({"nhead_k": 3}, "nhead_q must be a multiple of nhead_k"),
        ({"dtype": "fp32"}, "dtype must be one of"),
    ],
)
def test_case_validates_its_shape(override, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        replace(KEY_TRANSLATION_SQUARE_FP16, **override)


def test_quick_cases_are_the_unmasked_square_gqa_shape() -> None:
    assert KEY_TRANSLATION_QUICK_CASES == (
        KeyTranslationCase(1, 256, 256, 8, 2, 64, "fp16"),
        KeyTranslationCase(1, 256, 256, 8, 2, 64, "bf16"),
    )
    assert KEY_TRANSLATION_SQUARE_BF16.case_id == "bf16-none-b1-sq256-sk256-hq8-hk2-d64"
    for case in KEY_TRANSLATION_QUICK_CASES:
        assert (case.mask, case.window, case.group) == ("none", 0, 4)
        assert case.output_shape == (1, 256, 8, 64)
        assert case.key_shape == (1, 256, 2, 64)


# ---------------------------------------------------------------------------
# Bit-equality analyzer
# ---------------------------------------------------------------------------


def _constant_output(case: KeyTranslationCase, value: float = 0.5) -> np.ndarray:
    return encode_bits(np.full(case.output_shape, value, dtype=np.float32), case.dtype)


def _planted_outputs(seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A finite FP16 output of the small shape with hashed values and some
    zeros; a copy with low-bit changes at every seventh element, the sign of
    every other zero flipped, and a few quiet NaNs; and a row selection that
    leaves one row out."""
    case = _SMALL
    count = int(np.prod(case.output_shape))
    index = np.arange(count)
    draw = _hash64(count, seed)
    base = ((draw & np.uint64(0x3FFF)) + np.uint64(0x0400)).astype(np.uint16)
    base[index % 11 == 0] = 0
    other = base.copy()
    change = index % 7 == 3
    other[change] ^= (index[change] % 3 + 1).astype(np.uint16)
    other[index % 22 == 0] ^= np.uint16(0x8000)
    other[index % 97 == 5] = np.uint16(0x7E00)
    rows = np.array([[True, True, False, True]])
    return base.reshape(case.output_shape), other.reshape(case.output_shape), rows


def _is_finite(bits: int) -> bool:
    return bits & 0x7C00 != 0x7C00


@pytest.mark.parametrize("case", KEY_TRANSLATION_QUICK_CASES, ids=_case_id)
def test_bit_comparison_accepts_only_identical_bits(case: KeyTranslationCase) -> None:
    base = _constant_output(case)
    same = compare_bits(case, base, base.copy())
    assert same.violations == () and same.compared_rows == 256
    assert same.first_mismatch is None and same.first_bits is None

    other = base.copy()
    other[0, 3, 5, 7] ^= 1
    other[0, 9, 5, 0] ^= 1
    other[0, 200, 1, 63] ^= 0x10
    found = compare_bits(case, base, other)
    assert found.violations == ("bit_mismatch=3",)
    assert found.head_mismatch_counts == ((0, 1, 0, 0, 0, 2, 0, 0),)
    assert found.first_mismatch == (0, 3, 5, 7)
    assert found.first_bits == (int(base[0, 3, 5, 7]), int(base[0, 3, 5, 7]) ^ 1)
    assert "0:3:5:7" in format_bit_comparison(found)


def test_bit_comparison_does_not_identify_signed_zeros() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    base = np.zeros(case.output_shape, dtype=np.uint16)
    other = base.copy()
    other[0, 1, 2, 3] = 0x8000
    found = compare_bits(case, base, other)
    assert found.violations == ("bit_mismatch=1",)
    assert (found.mismatch_count, found.zero_sign_count) == (1, 1)


@pytest.mark.parametrize("case", KEY_TRANSLATION_QUICK_CASES, ids=_case_id)
def test_bit_comparison_rejects_unwritten_and_non_finite_outputs(
    case: KeyTranslationCase,
) -> None:
    base = _constant_output(case)
    nan = {"fp16": 0x7E00, "bf16": 0x7FC0}[case.dtype]
    infinity = {"fp16": 0x7C00, "bf16": 0x7F80}[case.dtype]
    both = base.copy()
    both[0, 0, 0, 0] = nan
    # The same NaN in both outputs is equal bit for bit and still invalid.
    assert compare_bits(case, both, both.copy()).violations == ("invalid=2",)
    other = base.copy()
    other[0, 4, 4, 4] = infinity
    found = compare_bits(case, base, other)
    assert found.violations == ("invalid=1", "bit_mismatch=1")


def test_bit_comparison_judges_only_the_selected_rows() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    base = _constant_output(case)
    other = base.copy()
    other[0, 10, 0, 0] ^= 1
    rows = np.ones((1, 256), dtype=bool)
    rows[0, 10] = False
    assert compare_bits(case, base, other, rows).violations == ()
    assert compare_bits(case, base, other, ~rows).violations == ("bit_mismatch=1",)
    # A non-finite element is a violation on any row.
    other[0, 10, 0, 1] = 0x7E00
    assert compare_bits(case, base, other, rows).violations == ("invalid=1",)
    nothing = compare_bits(case, base, base, np.zeros((1, 256), dtype=bool))
    assert nothing.violations == ("no_row_compared",)


def test_analyzers_validate_their_outputs_and_rows() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    base = _constant_output(case)
    with pytest.raises(ValueError, match="base output must contain raw uint16 bits"):
        compare_bits(case, base.astype(np.float32), base)
    with pytest.raises(ValueError, match="other output shape"):
        compare_bits(case, base, base[:, :-1])
    with pytest.raises(ValueError, match="rows must be a boolean array"):
        compare_bits(case, base, base, np.ones((1, 256), dtype=np.int64))
    with pytest.raises(ValueError, match="rows must be a boolean array"):
        analyze_sweep(case, base, base, 1.0, 1.0, np.ones((1, 255), dtype=bool))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_bit_comparison_matches_its_scalar_specification(seed: int) -> None:
    case = _SMALL
    base, other, rows = _planted_outputs(seed)
    found = compare_bits(case, base, other, rows)

    invalid = mismatch = zero_sign = 0
    heads = [0] * case.nhead_q
    first = None
    for index in np.ndindex(case.output_shape):
        left, right = int(base[index]), int(other[index])
        invalid += (not _is_finite(left)) + (not _is_finite(right))
        if not rows[index[0], index[1]] or left == right:
            continue
        mismatch += 1
        heads[index[2]] += 1
        zero_sign += (left | right) & 0x7FFF == 0
        first = first or tuple(int(item) for item in index)
    assert mismatch and zero_sign and invalid
    assert found.invalid_count == invalid
    assert found.mismatch_count == mismatch
    assert found.zero_sign_count == zero_sign
    assert found.head_mismatch_counts == (tuple(heads),)
    assert found.first_mismatch == first
    assert found.compared_rows == int(np.count_nonzero(rows))


# ---------------------------------------------------------------------------
# Sweep analyzer
# ---------------------------------------------------------------------------


def test_sweep_analyzer_separates_residuals_at_the_ceiling() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    base = _constant_output(case)
    other = base.copy()
    other[0, 3, 5, 7] += 1
    step = 2.0**-11
    at = analyze_sweep(case, base, other, step, 1.0)
    assert at.violations == () and at.max_abs == step and at.exceed_count == 0
    assert (at.max_ulp, at.over_one_ulp_count) == (1, 0)
    assert at.exact_hit_rate == 1 - 1 / base.size
    assert at.worst_coordinate == (0, 3, 5, 7) and at.max_ceiling_ratio == 1.0
    below = analyze_sweep(case, base, other, np.nextafter(step, 0.0), 1.0)
    assert below.violations == (f"residual={step:.9g} beyond the ceiling at 1",)
    assert "beyond the ceiling" in format_sweep_result(below)


def test_sweep_analyzer_reports_what_passes_but_needs_explaining() -> None:
    """Two units in the last place are inside a four-unit ceiling and are still
    counted: a correct kernel is expected at one or below."""
    case = KEY_TRANSLATION_SQUARE_FP16
    base = _constant_output(case)
    other = base.copy()
    other[0, 0, 2, 1] += 2
    other[0, 1, 6, 9] -= 1
    ceiling = np.full((case.nhead_q, case.head_dim), 2.0e-3)
    ranges = np.ones((case.nhead_q, case.head_dim))
    ranges[:, 9] = 0.0
    found = analyze_sweep(case, base, other, ceiling, ranges)
    assert found.violations == ()
    assert (found.max_ulp, found.over_one_ulp_count) == (2, 1)
    assert found.head_max_ulp == ((0, 0, 2, 0, 0, 0, 1, 0),)
    assert found.head_max_abs[0][2] == 2.0**-10
    # Below 0.5 the spacing halves, and a zero value range is left out.
    assert found.head_max_abs[0][6] == 2.0**-12
    assert found.max_normalized == 2.0**-10


def test_sweep_analyzer_rejects_invalid_outputs_and_ceilings() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    base = _constant_output(case)
    other = base.copy()
    other[0, 0, 0, 0] = 0x7E00
    assert analyze_sweep(case, base, other, 1.0, 1.0).violations == ("invalid=1",)
    rows = np.zeros((1, 256), dtype=bool)
    empty = analyze_sweep(case, base, base, 1.0, 1.0, rows)
    assert empty.violations == ("no_coordinate_compared",)
    assert empty.worst_coordinate is None and empty.exact_hit_rate == 0.0
    for ceiling in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="ceiling must be positive and finite"):
            analyze_sweep(case, base, base, ceiling, 1.0)
    for spread in (-1.0, float("nan")):
        with pytest.raises(ValueError, match="value range must be non-negative"):
            analyze_sweep(case, base, base, 1.0, spread)


@pytest.mark.parametrize("seed", [4, 5, 6])
def test_sweep_analyzer_matches_its_scalar_specification(seed: int) -> None:
    case = _SMALL
    base, other, rows = _planted_outputs(seed)
    ceiling = 3.0e-4 * (1 + np.arange(case.nhead_q))[:, None] * np.ones(case.head_dim)
    ranges = np.ones((case.nhead_q, case.head_dim))
    ranges[:, ::5] = 0.0
    found = analyze_sweep(case, base, other, ceiling, ranges, rows)

    invalid = compared = exceed = hits = over = 0
    max_abs = max_normalized = 0.0
    max_ulp = 0
    for index in np.ndindex(case.output_shape):
        left, right = int(base[index]), int(other[index])
        invalid += (not _is_finite(left)) + (not _is_finite(right))
        if not (rows[index[0], index[1]] and _is_finite(left) and _is_finite(right)):
            continue
        compared += 1
        hits += left == right
        residual = abs(
            float(decode_bits(left, case.dtype)) - float(decode_bits(right, case.dtype))
        )
        distance = abs(
            int(_ordered_array(np.uint16(left))) - int(_ordered_array(np.uint16(right)))
        )
        exceed += residual > ceiling[index[2], index[3]]
        over += distance > 1
        max_abs = max(max_abs, residual)
        max_ulp = max(max_ulp, distance)
        if ranges[index[2], index[3]] > 0.0:
            max_normalized = max(max_normalized, residual / ranges[index[2], index[3]])
    assert exceed and over and hits and invalid
    assert found.invalid_count == invalid
    assert found.exceed_count == exceed
    assert found.over_one_ulp_count == over
    assert found.max_abs == max_abs
    assert found.max_ulp == max_ulp
    assert found.max_normalized == max_normalized
    assert found.exact_hit_rate == hits / compared


# ---------------------------------------------------------------------------
# Derived bounds
# ---------------------------------------------------------------------------

# The per-run bound of the Walsh baseline at four key tiles, for the query heads
# with the smallest (4) and the largest (64) score gap.
_PER_RUN = {
    "fp16": (1.0478852182e-03, 1.0550420434e-03),
    "bf16": (7.8764104318e-03, 7.8835916522e-03),
}
# The ceiling of sweep_128 at four key tiles: for the score gaps 4 and 64, on a
# coordinate of value range 1 and on one of value range 2.
_SWEEP_128_CEILING = {
    "fp16": (
        (2.0962770778e-03, 2.0967837172e-03),
        (2.1181903493e-03, 2.1262965809e-03),
    ),
    "bf16": (
        (1.5753327505e-02, 1.5753834145e-02),
        (1.5775289567e-02, 1.5783395799e-02),
    ),
}
# Four forward errors of each control at four key tiles, in the head with the
# largest score gap.
_FOUR_FORWARD_ERRORS = {
    "fp16": {"alternating_sign": 3.5642349785e-02, "bit_one_gate": 1.9869795510e-02},
    "bf16": {"alternating_sign": 6.3063655407e-02, "bit_one_gate": 4.7237338031e-02},
}
# Query heads of the quick cases with the score gaps 4 and 64.
_NARROW_HEAD, _WIDE_HEAD = 3, 4


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_per_run_error_is_the_key_permutation_bound_and_never_below_it(
    dtype: str,
) -> None:
    previous = 0.0
    for spread in (0.0, 0.75, 11.5, 5909.0, 11819.0):
        arguments = {
            "keys": 256,
            "key_tiles": _KEY_TILES,
            "value_max": 1.0,
            "score_spread": spread,
        }
        reference = permutation_bound(dtype, **arguments).per_run
        found = per_run_error(dtype, **arguments)
        assert reference < found <= reference * (1.0 + 2.0**-39)
        # It grows with the spread, so a spread rounded up keeps the bound.
        assert found > previous
        previous = found
    with pytest.raises(ValueError, match="keys must be a multiple of 8"):
        per_run_error(dtype, keys=250, key_tiles=4, value_max=1.0, score_spread=1.0)
    with pytest.raises(ValueError, match="normalizer error bound left its valid"):
        per_run_error(dtype, keys=256, key_tiles=4, value_max=1.0, score_spread=1e7)
    # A normalizer error of about 0.7: the bound exists and bounds nothing.
    with pytest.raises(ValueError, match="exceeds the largest value 1"):
        per_run_error(dtype, keys=256, key_tiles=4, value_max=1.0, score_spread=1.6e6)


@pytest.mark.parametrize("case", KEY_TRANSLATION_QUICK_CASES, ids=_case_id)
def test_forward_error_is_the_per_run_bound_of_the_case(
    case: KeyTranslationCase,
) -> None:
    sigma = score_scale_constant(_SCALE)
    gaps = score_gaps(case)
    assert (gaps[_NARROW_HEAD], gaps[_WIDE_HEAD]) == (4, 64)
    for head, pinned in zip((_NARROW_HEAD, _WIDE_HEAD), _PER_RUN[case.dtype]):
        # A power-of-two gap times the FP32 scale constant is exact in binary64.
        spread = float(sigma * gaps[head])
        found = forward_error(case, key_tiles=_KEY_TILES, score_spread=spread)
        assert found == pytest.approx(pinned, rel=1e-8)
        assert found == per_run_error(
            case.dtype,
            keys=case.seqlen_k,
            key_tiles=_KEY_TILES,
            value_max=1.0,
            score_spread=spread,
        )


@pytest.mark.parametrize("case", KEY_TRANSLATION_QUICK_CASES, ids=_case_id)
def test_sweep_ceiling_is_the_derived_bound_per_head_and_coordinate(
    case: KeyTranslationCase,
) -> None:
    """``tau = Delta_V tanh(eta ln2 / 2) + T_run(sigma g) + T_run(sigma g + 2 eta)``
    with ``eta = u sigma g (1 + lambda / 8)``, per query head and coordinate. The
    scalar specification below encloses it in exact rationals: ``tanh(x) <= x``
    above, a rational under ``ln 2`` below."""
    _, position_k = aligned_positions(case)
    v = values(case, position_k)
    ranges = value_ranges(case, v)
    sigma = score_scale_constant(_SCALE)
    gaps = score_gaps(case)
    ln2_below = Fraction(6931471805599453, 10**16)
    ln2_above = Fraction(6931471805599454, 10**16)

    previous = None
    for factor in SWEEP_FACTORS:
        ceiling = sweep_ceiling(case, factor, v, key_tiles=_KEY_TILES, scale=_SCALE)
        assert ceiling.shape == (case.nhead_q, case.head_dim)
        assert not ceiling.flags.writeable
        for head in range(case.nhead_q):
            spread = sigma * gaps[head]
            eta = _FP32_UNIT * spread * (1 + Fraction(factor, 8))
            base = forward_error(case, key_tiles=_KEY_TILES, score_spread=float(spread))
            moved = forward_error(
                case,
                key_tiles=_KEY_TILES,
                score_spread=_float_not_below(spread + 2 * eta),
            )
            per_run = Fraction(base) + Fraction(moved)
            for coordinate in (0, 1, 2, 63):
                value_range = Fraction(float(ranges[head, coordinate]))
                found = Fraction(float(ceiling[head, coordinate]))
                below = value_range * eta * ln2_below / 2 + per_run
                above = value_range * eta * ln2_above / 2 + per_run
                assert below < above <= found <= above * (1 + Fraction(1, 1 << 50))
        # The value range enters: coordinates 0 and 1 have range 1, the rest 2.
        assert np.all(ceiling[:, 0] == ceiling[:, 1])
        assert np.all(ceiling[:, 2:] == ceiling[:, 2:3])
        assert np.all(ceiling[:, 2] > ceiling[:, 0])
        # The ceiling grows with the translation.
        assert previous is None or np.all(ceiling > previous)
        previous = ceiling

    for head, pinned in zip((_NARROW_HEAD, _WIDE_HEAD), _SWEEP_128_CEILING[case.dtype]):
        assert previous[head, 0] == pytest.approx(pinned[0], rel=1e-8)
        assert previous[head, 2] == pytest.approx(pinned[1], rel=1e-8)
    # More key tiles mean more rescales, so a larger bound.
    more = sweep_ceiling(case, 128, v, key_tiles=2 * _KEY_TILES, scale=_SCALE)
    assert np.all(more > previous)


def test_sweep_ceiling_refuses_what_it_is_not_derived_for() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    _, position_k = aligned_positions(case)
    v = values(case, position_k)
    with pytest.raises(ValueError, match="sweep factor must be one of"):
        sweep_ceiling(case, 3, v, key_tiles=_KEY_TILES, scale=_SCALE)
    with pytest.raises(ValueError, match="scale must be positive and finite"):
        sweep_ceiling(case, 8, v, key_tiles=_KEY_TILES, scale=0.0)
    with pytest.raises(ValueError, match="key_tiles must lie in"):
        sweep_ceiling(case, 8, v, key_tiles=0, scale=_SCALE)
    with pytest.raises(ValueError, match="V shape"):
        sweep_ceiling(case, 8, v[:, :-1], key_tiles=_KEY_TILES, scale=_SCALE)
    half = v.copy()
    half[0, 5, 1, 9] = 0.5
    for foreign in (half, 2.0 * v, np.zeros_like(v)):
        with pytest.raises(ValueError, match=r"derived for V in \{0, \+1, -1\}"):
            sweep_ceiling(case, 8, foreign, key_tiles=_KEY_TILES, scale=_SCALE)


def test_sweep_ceiling_rows_are_the_rows_the_ceiling_is_derived_for() -> None:
    position = np.arange(256, dtype=np.int64)[None, :]
    base = baseline_levels(position, position, Baseline.WALSH)
    counts = {}
    for factor in SWEEP_FACTORS:
        other = translated_levels(position, position, sweep_translation(factor))
        rows = sweep_ceiling_rows(base, other, factor)
        assert np.array_equal(rows, classify_rows(base, other).ceiling)
        counts[factor] = int(np.count_nonzero(rows))
    assert counts == {1: 256, 2: 256, 4: 144, 8: 0, 16: 144, 32: 256, 64: 256, 128: 256}

    # The levels of another launch of the sweep.
    other = translated_levels(position, position, sweep_translation(32))
    with pytest.raises(ValueError, match=r"sweep_16: 256 rows .* first at b:q=0:0"):
        sweep_ceiling_rows(base, other, 16)
    with pytest.raises(ValueError, match="sweep factor must be one of"):
        sweep_ceiling_rows(base, other, 3)

    def pair(levels: tuple[int, ...], moved: tuple[int, ...]):
        return np.array([[levels]]), np.array([[moved]])

    refused = "left to the ceiling without the levels it is derived for"
    for levels, moved in (
        ((0, 16), (1, 17)),  # a baseline gap of two score gaps
        ((0, 8, 4), (1, 9, 5)),  # a third baseline level
        ((8, 16), (9, 17)),  # no baseline level at zero
        ((0, 8), (1, 10)),  # a shift that is not common to the row
    ):
        with pytest.raises(ValueError, match=refused):
            sweep_ceiling_rows(*pair(levels, moved), 1)
    # A row held to bit equality is not the ceiling's to judge.
    assert not np.any(sweep_ceiling_rows(*pair((0, 16), (16, 32)), 16))
    # A foreign level at an illegal key does not count.
    legal = np.array([[[True, True, False]]])
    assert np.all(sweep_ceiling_rows(*pair((0, 8, 99), (1, 9, 5)), 1, legal))


@pytest.mark.parametrize("case", KEY_TRANSLATION_QUICK_CASES, ids=_case_id)
def test_control_forward_error_covers_the_baseline_and_the_control(
    case: KeyTranslationCase,
) -> None:
    """Per query head, the per-run bound at the control's logit spread:
    ``2**10 sigma g_h`` under the sign control and ``2**9 sigma g_h`` under the
    gate. The zero baseline has spread 0 and a smaller bound."""
    position_q, position_k = aligned_positions(case)
    v = values(case, position_k)
    sigma = score_scale_constant(_SCALE)
    baseline = forward_error(case, key_tiles=_KEY_TILES, score_spread=0.0)
    for control, gaps_spanned in (
        (Control.ALTERNATING_SIGN, 1 << 10),
        (Control.BIT_ONE_GATE, 1 << 9),
    ):
        levels = control_levels(position_q, position_k, control)
        errors = control_forward_error(
            case, levels, v, key_tiles=_KEY_TILES, scale=_SCALE
        )
        assert errors.shape == (case.nhead_q,) and not errors.flags.writeable
        for head, gap in enumerate(score_gaps(case)):
            spread = float(sigma * gap * gaps_spanned)
            assert errors[head] == forward_error(
                case, key_tiles=_KEY_TILES, score_spread=spread
            )
            assert errors[head] > baseline
        assert 4.0 * errors[_WIDE_HEAD] == pytest.approx(
            _FOUR_FORWARD_ERRORS[case.dtype][control.value], rel=1e-8
        )
        assert errors.max() == errors[_WIDE_HEAD]
        # With it, every row and head of the quick fixture is designated.
        designation = designate_control(case, control, levels, v, errors, scale=_SCALE)
        assert designation.head_counts == (case.seqlen_q,) * case.nhead_q
        assert designation.forward_error == tuple(errors.tolist())

    # Rows that keep one level have the baseline's bound.
    flat = control_forward_error(
        case, np.zeros_like(levels), v, key_tiles=_KEY_TILES, scale=_SCALE
    )
    assert np.all(flat == baseline)


def test_control_forward_error_refuses_what_it_is_not_derived_for() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    position_q, position_k = aligned_positions(case)
    v = values(case, position_k)
    levels = control_levels(position_q, position_k, Control.ALTERNATING_SIGN)

    def evaluate(levels: np.ndarray, v: np.ndarray = v, legal=None) -> np.ndarray:
        return control_forward_error(
            case, levels, v, key_tiles=_KEY_TILES, scale=_SCALE, legal=legal
        )

    # 3 * 4096 eighths is not a power of two: its logit is rounded.
    with pytest.raises(ValueError, match="not zero or a signed power of two"):
        evaluate(3 * levels)
    # At an illegal key it does not count, and the spread is the legal keys'.
    mixed = levels.copy()
    mixed[:, :, 1::2] *= 3
    legal = np.ones(levels.shape, dtype=bool)
    legal[:, :, 1::2] = False
    assert np.all(evaluate(mixed, legal=legal) == evaluate(np.zeros_like(levels)))
    with pytest.raises(ValueError, match=r"\[B, Sq, Sk\] integer array"):
        evaluate(levels.astype(np.float64))
    with pytest.raises(ValueError, match="levels do not match the case shape"):
        evaluate(levels[:, :-1])
    with pytest.raises(ValueError, match=r"derived for V in \{0, \+1, -1\}"):
        evaluate(levels, 2.0 * v)
    with pytest.raises(ValueError, match="a row has no legal key"):
        evaluate(levels, legal=np.zeros(levels.shape, dtype=bool))


# ---------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------


def _quick_designation(control: Control, forward_error=1.0e-2, legal=None):
    case = KEY_TRANSLATION_SQUARE_FP16
    position_q, position_k = aligned_positions(case)
    return designate_control(
        case,
        control,
        control_levels(position_q, position_k, control),
        values(case, position_k),
        forward_error,
        legal,
        scale=_SCALE,
    )


@pytest.mark.parametrize("control", list(Control))
def test_every_row_and_head_of_the_quick_fixture_is_designated(
    control: Control,
) -> None:
    designation = _quick_designation(control)
    assert designation.coordinate == control.coordinate
    assert designation.head_counts == (256,) * 8
    assert np.all(designation.high_count == 128)
    assert np.all(designation.legal_count == 256)
    # Half the keys carry the indicator; the separation is rounded toward zero.
    assert np.all(designation.separation == np.nextafter(0.5, 0.0))
    assert designation.forward_error == (1.0e-2,) * 8


def test_designation_needs_four_forward_errors_of_separation() -> None:
    control = Control.ALTERNATING_SIGN
    assert _quick_designation(control, 0.1249).head_counts == (256,) * 8
    with pytest.raises(ValueError, match=r"query heads \[0, 1, 2, 3, 4, 5, 6, 7\]"):
        _quick_designation(control, 0.125)
    errors = np.full(8, 1.0e-2)
    errors[3] = 0.2
    with pytest.raises(ValueError, match=r"query heads \[3\] have no designated row"):
        _quick_designation(control, errors)
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(ValueError, match="forward error must be positive"):
            _quick_designation(control, bad)


def test_one_key_rows_are_never_control_witnesses() -> None:
    legal = np.ones((1, 256, 256), dtype=bool)
    legal[0, 7, :] = False
    legal[0, 7, 7] = True
    # Row 9 keeps only even keys: all of them at one level under the sign control.
    legal[0, 9, 1::2] = False
    designation = _quick_designation(Control.ALTERNATING_SIGN, legal=legal)
    assert not np.any(designation.designated[0, 7])
    assert designation.high_count[0, 7] == 1
    assert not np.any(designation.designated[0, 9])
    assert designation.head_counts == (254,) * 8


def test_designation_counts_the_weight_the_lower_keys_keep() -> None:
    """With the two key groups one eighth of a score gap apart, the lower
    group keeps about ``exp(-g_h / 64)`` of the weight per key. Only the head with
    the largest gap, ``g_h = 64``, still separates enough."""
    case = KEY_TRANSLATION_SQUARE_FP16
    position_q, position_k = aligned_positions(case)
    control = Control.BIT_ONE_GATE
    v = values(case, position_k)
    levels = control_levels(position_q, position_k, control)
    # Levels 1 on the keys with bit 1 set and 0 elsewhere, in every row.
    shallow = np.sign(levels) * np.sign(levels[:, :, 2:3])
    assert set(np.unique(shallow)) == {0, 1}
    with pytest.raises(ValueError, match=r"query heads \[0, 1, 2, 3, 5, 6, 7\]"):
        designate_control(case, control, shallow, v, 1.0e-3, scale=_SCALE)
    # The gap is counted at the scale the launch passes: at twice the scale the
    # two heads with ``g_h = 32`` separate as well.
    with pytest.raises(ValueError, match=r"query heads \[1, 2, 3, 6, 7\]"):
        designate_control(case, control, shallow, v, 1.0e-3, scale=2 * _SCALE)
    for scale in (0.0, float("inf")):
        with pytest.raises(ValueError, match="scale must be positive and finite"):
            designate_control(case, control, shallow, v, 1.0e-3, scale=scale)


def test_designation_validates_its_inputs() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    position_q, position_k = aligned_positions(case)
    levels = control_levels(position_q, position_k, Control.BIT_ONE_GATE)
    v = values(case, position_k)
    control = Control.BIT_ONE_GATE
    with pytest.raises(ValueError, match=r"\[B, Sq, Sk\] integer array"):
        designate_control(
            case, control, levels.astype(np.float64), v, 1.0e-2, scale=_SCALE
        )
    with pytest.raises(ValueError, match="levels do not match the case shape"):
        designate_control(case, control, levels[:, :-1], v, 1.0e-2, scale=_SCALE)
    with pytest.raises(ValueError, match="V must be a finite array"):
        designate_control(case, control, levels, v[:, :-1], 1.0e-2, scale=_SCALE)
    with pytest.raises(ValueError, match="a row has no legal key"):
        designate_control(
            case,
            control,
            levels,
            v,
            1.0e-2,
            np.zeros(levels.shape, dtype=bool),
            scale=_SCALE,
        )


def _control_outputs(control: Control) -> tuple[np.ndarray, np.ndarray]:
    """A baseline at 1/2 and a control that reaches 1 on its coordinate."""
    case = KEY_TRANSLATION_SQUARE_FP16
    base = _constant_output(case)
    other = base.copy()
    other[..., control.coordinate] = _constant_output(case, 1.0)[..., 0]
    return base, other


@pytest.mark.parametrize("control", list(Control))
def test_control_must_leave_the_baseline_on_every_designated_pair(
    control: Control,
) -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    designation = _quick_designation(control)
    base, other = _control_outputs(control)
    passed = analyze_control(case, base, other, designation)
    assert passed.violations == () and passed.designated_count == 256 * 8
    assert passed.min_separation == 0.5 and passed.first_unseparated is None

    # The subject ignores the token-dependent change in query heads 2 and 6.
    other[0, 40:, 2, :] = base[0, 40:, 2, :]
    other[0, 5, 6, :] = base[0, 5, 6, :]
    failed = analyze_control(case, base, other, designation)
    assert failed.violations == ("unseparated=217 in query heads [2, 6]",)
    assert failed.head_unseparated_counts == (0, 0, 216, 0, 0, 0, 1, 0)
    assert failed.first_unseparated == (0, 5, 6)
    assert "b:q:h=0:5:6" in format_control_result(failed)


def test_control_separation_is_strict_and_reads_its_own_coordinate() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    control = Control.BIT_ONE_GATE
    # 2 eps = 2**-11: one FP16 step at 1/2 is not more than two forward errors.
    designation = _quick_designation(control, 2.0**-12)
    base = _constant_output(case)
    other = base.copy()
    other[..., control.coordinate] += 1
    assert analyze_control(case, base, other, designation).unseparated_count == 256 * 8
    other[..., control.coordinate] += 1
    assert analyze_control(case, base, other, designation).violations == ()
    # A change on another coordinate is not a separation.
    elsewhere = base.copy()
    elsewhere[..., 0] += 100
    assert analyze_control(case, base, elsewhere, designation).unseparated_count == 2048


def test_control_analyzer_rejects_invalid_outputs_and_foreign_designations() -> None:
    case = KEY_TRANSLATION_SQUARE_FP16
    control = Control.ALTERNATING_SIGN
    designation = _quick_designation(control)
    base, other = _control_outputs(control)
    other[0, 3, 4, control.coordinate] = 0x7E00
    found = analyze_control(case, base, other, designation)
    assert found.violations == ("invalid=1", "unseparated=1 in query heads [4]")
    with pytest.raises(ValueError, match="designation does not match the case shape"):
        analyze_control(
            _SMALL, _constant_output(_SMALL), _constant_output(_SMALL), designation
        )
    nothing = replace(designation, designated=np.zeros_like(designation.designated))
    found = analyze_control(case, base, base, nothing)
    assert found.violations == ("no_pair_designated",)


# ---------------------------------------------------------------------------
# Lowered arithmetic path of the unmasked specifications
# ---------------------------------------------------------------------------

from ._dense_subject import (
    KEY_TRANSLATION_SUBJECT_CASES,
    resolve_dense_subject,
)
from ._key_translation_path import (
    REDERIVE,
    fp_environment_violations,
    trace_logit_cone,
    verified_translation_path,
)
from ._permutation_path import (
    _F32_INITIAL_MAX,
    _F32_LOG2E,
    _F32_ONE,
    classify_unmasked_path,
    expected_chain_counts,
    expected_path_counts,
    fp_mode_violations,
    trace_mfma_operands,
)
from .test_permutation_contracts import (
    _code_object,
    _replace_once,
    _substitute_once,
)


def _subject_id(item: tuple[str, KeyTranslationCase]) -> str:
    return f"{item[0]}-{item[1].case_id}"


_PATH_SUBJECT_CASES = tuple(
    item for item in KEY_TRANSLATION_SUBJECT_CASES if item[1].dtype in ("fp16", "bf16")
)


@cache
def _lowered_subject(
    arch: str, case: KeyTranslationCase, llvm_flavor: str | None = None
) -> tuple[str, object]:
    """Lower one case's dispatch-resolved spec to LLVM IR text on the CPU."""
    from rocke.core.lower_llvm import lower_kernel_to_llvm

    from kernels.gfx942.attention_dense import build_attention_dense

    assert arch == "gfx942", "the path check models the gfx942 dense body"
    spec = resolve_dense_subject(arch, case).tuning_spec.kernel_spec
    kernel = build_attention_dense(spec, arch=arch)
    return lower_kernel_to_llvm(kernel, arch=arch, llvm_flavor=llvm_flavor), spec


@pytest.mark.parametrize("subject_case", _PATH_SUBJECT_CASES, ids=_subject_id)
def test_lowered_unmasked_path_is_the_one_the_tolerance_models(
    subject_case: tuple[str, KeyTranslationCase],
) -> None:
    """The tolerance is derived for one arithmetic path. Any floating-point
    instruction outside it fails here: the tolerance is re-derived, never
    widened."""
    arch, case = subject_case
    ir, spec = _lowered_subject(arch, case)
    violations, counts = classify_unmasked_path(ir, case.dtype, spec.block_n)
    assert not violations, f"{REDERIVE}: " + "; ".join(violations)
    assert counts == expected_path_counts(spec.block_n, spec.head_size)


@pytest.mark.parametrize("subject_case", _PATH_SUBJECT_CASES, ids=_subject_id)
def test_lowered_mfma_operands_reach_the_stored_tensors(
    subject_case: tuple[str, KeyTranslationCase],
) -> None:
    """The tolerance counts ``seqlen_k`` products per output element in chains
    of eight-product atoms, and takes each product as one cast probability
    times one value."""
    arch, case = subject_case
    ir, spec = _lowered_subject(arch, case)
    violations, counts = trace_mfma_operands(ir, case.dtype)
    assert not violations, f"{REDERIVE}: " + "; ".join(violations)
    fills = {name: counts.pop(name) for name in ("k_fills", "v_fills")}
    assert all(fills.values()), fills
    assert counts == expected_chain_counts(spec.block_n, spec.head_size)


@pytest.mark.parametrize("subject_case", _PATH_SUBJECT_CASES, ids=_subject_id)
def test_lowered_logit_cone_keeps_q_and_k_in_the_scores(
    subject_case: tuple[str, KeyTranslationCase],
) -> None:
    """The relation compares two launches as if they shared every weight, every
    rescale and the normalizer, whenever the rows' levels allow it. That holds
    when nothing computed from Q or K reaches V's region, the accumulator, the
    output product, the output cast, or the output store except through the
    logit path: scores, scale, maxnum, fsub, exp2."""
    arch, case = subject_case
    ir, spec = _lowered_subject(arch, case)
    violations, _counts = trace_logit_cone(ir, case.dtype)
    assert not violations, f"{REDERIVE}: " + "; ".join(violations)


@pytest.mark.parametrize("subject_case", _PATH_SUBJECT_CASES, ids=_subject_id)
def test_no_fp_environment_intrinsic(
    subject_case: tuple[str, KeyTranslationCase],
) -> None:
    """The tolerance assumes the kernel's rounding mode is set by its descriptor
    and never changed at runtime."""
    arch, case = subject_case
    ir, _spec = _lowered_subject(arch, case)
    violations = fp_environment_violations(ir)
    assert not violations, f"{REDERIVE}: " + "; ".join(violations)


def _gate_refuses(edited: str, spec, match: str) -> None:
    """The lane's pre-launch gate refuses an edited FP16 quick kernel, with the
    message of the check that found the edit."""
    from .test_permutation_contracts import _code_object

    _MODELED_MODE = 0x00AF0310
    with pytest.raises(AssertionError) as refusal:
        verified_translation_path(
            edited,
            "fp16",
            seqlen_k=KEY_TRANSLATION_SQUARE_FP16.seqlen_k,
            block_n=int(spec.block_n),
            head_size=int(spec.head_size),
            code_object=_code_object(spec.kernel_name(), _MODELED_MODE),
            kernel_name=spec.kernel_name(),
        )
    message = str(refusal.value)
    assert REDERIVE in message and match in message, message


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
        (
            _replace_once(f"fdiv float {_F32_ONE},", "fdiv float 0x4000000000000000,"),
            "expected one fdiv 1.0",
        ),
        (
            _replace_once(" to half", " to bfloat"),
            "cast to a type other than half",
        ),
        (
            _substitute_once(
                r"(\ndeclare float @llvm\.maxnum\.f32)",
                r"\ndeclare void @llvm.set.rounding(i32)\1",
            ),
            "floating-point environment intrinsic @llvm.set.rounding",
        ),
    ],
    ids=[
        "fast-math",
        "fpmath",
        "half-the-key-tiles",
        "reciprocal-of-two",
        "probability-cast-type",
        "rounding-mode-intrinsic",
    ],
)
def test_path_check_rejects_each_unmodeled_change(edit, match: str) -> None:
    ir, spec = _lowered_subject("gfx942", KEY_TRANSLATION_SQUARE_FP16)
    edited = edit(ir)
    _gate_refuses(edited, spec, match)


def _from_logit(pattern: str, replacement: str):
    """An edit that routes a tainted value (from Q or K) into the place
    ``pattern`` matches."""

    def edit(ir: str) -> str:
        score_scale = re.search(
            r"(%fmul\d+) = fmul float (%[-\w.]+), (%[-\w.]+)\n",
            ir,
        )
        assert score_scale, "no score scale in the lowered IR"
        edited, count = re.subn(
            pattern,
            replacement.replace("{qk}", score_scale.group(1)),
            ir,
            count=1,
        )
        assert count == 1, f"edit pattern {pattern!r} not in the lowered IR"
        return edited

    return edit


@pytest.mark.parametrize(
    "edit,match",
    [
        (
            _from_logit(
                r"(%fadd\d+) = fadd float (%fadd\d+), (%exp2f\d+)\n",
                r"\1 = fadd float {qk}, \3\n",
            ),
            "Q or K reaches fadd",
        ),
        (
            _from_logit(
                r"\n(\s+)(%[-\w.]+ = fptrunc float )%exp2f\d+( to half\n)",
                r"\n\1\2{qk}\3",
            ),
            "Q or K reaches a cast",
        ),
    ],
    ids=[
        "scores-in-the-normalizer",
        "scores-in-a-weight-cast",
    ],
)
def test_logit_cone_rejects_each_escape(edit, match: str) -> None:
    ir, spec = _lowered_subject("gfx942", KEY_TRANSLATION_SQUARE_FP16)
    edited = edit(ir)
    violations, _ = trace_logit_cone(edited, "fp16")
    assert any(match in item for item in violations), violations
    _gate_refuses(edited, spec, match)


@pytest.mark.parametrize("subject_case", _PATH_SUBJECT_CASES, ids=_subject_id)
def test_key_tile_count_is_read_from_the_lowered_kernel(
    subject_case: tuple[str, KeyTranslationCase],
) -> None:
    """The tolerance's tile count comes from the kernel a launch compiles, after
    the whole path check: the GPU lane calls this on the artifact before
    launching."""
    from rocke.helpers.compile import compile_kernel

    from kernels.gfx942.attention_dense import build_attention_dense

    arch, case = subject_case
    ir, spec = _lowered_subject(arch, case)
    subject = resolve_dense_subject(arch, case)
    kernel = build_attention_dense(spec, arch=arch)
    artifact = compile_kernel(
        kernel, arch=arch, backend="python", capture_ir_text=False
    )
    tiles = verified_translation_path(
        ir,
        case.dtype,
        seqlen_k=case.seqlen_k,
        block_n=int(spec.block_n),
        head_size=int(spec.head_size),
        code_object=artifact.hsaco,
        kernel_name=artifact.kernel_name,
    )
    assert tiles == case.seqlen_k // spec.block_n
    assert tiles == subject.key_tiles(case.seqlen_k)

    halved = ir.replace(
        f"sdiv i32 %seqlen_kv, {spec.block_n}",
        f"sdiv i32 %seqlen_kv, {2 * spec.block_n}",
        1,
    )
    assert halved != ir
    with pytest.raises(AssertionError, match="key-tile loop bound"):
        verified_translation_path(
            halved,
            case.dtype,
            seqlen_k=case.seqlen_k,
            block_n=int(spec.block_n),
            head_size=int(spec.head_size),
            code_object=artifact.hsaco,
            kernel_name=artifact.kernel_name,
        )
    with pytest.raises(AssertionError, match="are not whole tiles"):
        verified_translation_path(
            ir,
            case.dtype,
            seqlen_k=case.seqlen_k + 8,
            block_n=int(spec.block_n),
            head_size=int(spec.head_size),
            code_object=artifact.hsaco,
            kernel_name=artifact.kernel_name,
        )


@pytest.mark.parametrize("llvm_flavor", ("llvm20", "llvm22", "llvm23", "llvm24"))
@pytest.mark.parametrize("subject_case", _PATH_SUBJECT_CASES, ids=_subject_id)
def test_path_checks_read_every_compiler_lane(
    subject_case: tuple[str, KeyTranslationCase], llvm_flavor: str
) -> None:
    """The IR text differs between compiler lanes; the modeled path does not.
    The GPU lane applies the checks to whatever its compiler lane lowers."""
    arch, case = subject_case
    ir, spec = _lowered_subject(arch, case, llvm_flavor)
    violations, _counts = trace_logit_cone(ir, case.dtype)
    assert not violations, f"{REDERIVE}: " + "; ".join(violations)
    path_violations = classify_unmasked_path(ir, case.dtype, spec.block_n)[0]
    assert not path_violations, f"{REDERIVE}: " + "; ".join(path_violations)


_MODELED_MODE = 0x00AF0310


def test_fp_mode_is_read_from_the_kernel_descriptor() -> None:
    """The tolerance assumes round-to-nearest-even with subnormals kept."""
    from ._permutation_path import kernel_descriptor_words

    modeled = _code_object("kernel", _MODELED_MODE)
    assert kernel_descriptor_words(modeled) == {"kernel.kd": _MODELED_MODE}
    assert not fp_mode_violations(modeled, "kernel")

    toward_zero = _code_object("kernel", _MODELED_MODE | (3 << 12))
    assert fp_mode_violations(toward_zero, "kernel") == [
        "float_round_mode_32=3, expected 0 (compute_pgm_rsrc1=0x00af3310)"
    ]
    assert fp_mode_violations(modeled, "other") == [
        "no kernel descriptor other.kd in the code object"
    ]


# ---------------------------------------------------------------------------
# Modeled defects: each defect is a one-line edit of the FP32 model.
# ---------------------------------------------------------------------------

_LOG2E = np.float32(1.4426950408889634)
_BLOCK_N = 64


def _f32_to_bf16_rne(values: np.ndarray) -> np.ndarray:
    raw = values.astype(np.float32).view(np.uint32).astype(np.uint64)
    rounded = (raw + 0x7FFF + ((raw >> 16) & 1)) >> 16
    return rounded.astype(np.uint16)


def _bf16_to_f32(raw: np.ndarray) -> np.ndarray:
    return (raw.astype(np.uint32) << 16).view(np.float32)


def _round_to_dtype(values: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "fp16":
        return values.astype(np.float16).astype(np.float32)
    return _bf16_to_f32(_f32_to_bf16_rne(values)).reshape(values.shape)


def _store_bits(values: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "fp16":
        return values.astype(np.float16).view(np.uint16)
    return _f32_to_bf16_rne(values).reshape(values.shape)


def _model_output(
    case: KeyTranslationCase,
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    *,
    defect: str | None = None,
) -> np.ndarray:
    """FP32 numpy model of one launch of the unmasked single-pass path.

    Inputs are ``[B, S, H, D]`` with ``B = 1``; squeeze the batch dimension."""
    assert case.batch == 1
    sigma = np.float32(np.float32(_SCALE) * _LOG2E)
    q3, k3, v3 = q[0], k[0], v[0]
    out3 = np.empty(case.output_shape[1:], dtype=np.uint16)
    route = [h % case.nhead_k for h in range(case.nhead_q)]
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for h in range(case.nhead_q):
            kk = k3[:, route[h], :].astype(np.float64)
            vv = v3[:, route[h], :].astype(np.float32)
            qq = q3[:, h, :].astype(np.float64)
            if defect == "prescaled_q":
                qs = (qq.astype(np.float32) * sigma).astype(np.float32)
                scores = np.zeros((case.seqlen_q, case.seqlen_k), dtype=np.float32)
                k32 = kk.astype(np.float32)
                for d in range(case.head_dim):
                    scores = scores + qs[:, d, None] * k32[None, :, d]
            else:
                raw = qq @ kk.T
                assert np.array_equal(raw, raw.astype(np.float32))
                scores = raw.astype(np.float32) * sigma
            if defect == "clamp":
                scores = np.clip(scores, np.float32(-16.0), np.float32(16.0))
            init = 0.0 if defect == "zero_initial_max" else -1e30
            running = np.full(case.seqlen_q, init, dtype=np.float32)
            norm = np.zeros(case.seqlen_q, dtype=np.float32)
            accum = np.zeros((case.seqlen_q, case.head_dim), dtype=np.float32)
            for first in range(0, case.seqlen_k, _BLOCK_N):
                tile = scores[:, first : first + _BLOCK_N]
                new = np.maximum(running, tile.max(axis=1))
                if defect == "absolute_exp":
                    rescale = np.ones(case.seqlen_q, dtype=np.float32)
                    weights = np.exp2(tile)
                else:
                    rescale = np.exp2(running - new)
                    weights = np.exp2(tile - new[:, None])
                norm = norm * rescale + weights.sum(axis=1, dtype=np.float32)
                accum = accum * rescale[:, None] + (
                    _round_to_dtype(weights, case.dtype) @ vv[first : first + _BLOCK_N]
                )
                running = new
            rcp = np.float32(1.0) / norm
            out3[:, h, :] = _store_bits(
                (accum * rcp[:, None]).astype(np.float32), case.dtype
            )
    return out3[np.newaxis]


def _model_fixture(case: KeyTranslationCase, defect: str | None = None):
    """Build the fixture inputs and run the model on selected launches."""
    pos_q, pos_k = aligned_positions(case)
    q_arr = decode_bits(encode_bits(queries(case, pos_q), case.dtype), case.dtype)
    v_arr = decode_bits(encode_bits(values(case, pos_k), case.dtype), case.dtype)
    runs = {}
    for baseline in Baseline:
        k_num = baseline_key_numerators(pos_k, baseline)
        k_arr = decode_bits(
            encode_bits(keys_from_numerators(case, k_num), case.dtype),
            case.dtype,
        )
        runs[baseline.value] = _model_output(case, q_arr, k_arr, v_arr, defect=defect)
    for translation in _translations():
        k_num = translated_key_numerators(pos_k, translation)
        k_arr = decode_bits(
            encode_bits(keys_from_numerators(case, k_num), case.dtype),
            case.dtype,
        )
        runs[translation.name] = _model_output(case, q_arr, k_arr, v_arr, defect=defect)
    for control in Control:
        k_num = control_key_numerators(pos_k, control)
        k_arr = decode_bits(
            encode_bits(keys_from_numerators(case, k_num), case.dtype),
            case.dtype,
        )
        runs[control.value] = _model_output(case, q_arr, k_arr, v_arr, defect=defect)
    return runs


@pytest.mark.parametrize("case", KEY_TRANSLATION_QUICK_CASES, ids=_case_id)
def test_model_correct_path_is_bit_equal(case: KeyTranslationCase) -> None:
    """The correct FP32 model gives bit-equal outputs on A, B1, B2 against
    their baselines."""
    runs = _model_fixture(case)
    for name, base in (
        ("extreme", "zero"),
        ("unit_gaps", "walsh"),
        ("mixed_gaps", "walsh"),
    ):
        assert np.array_equal(runs[name], runs[base]), (
            f"{case.dtype} {name} vs {base}: "
            f"{int((runs[name] != runs[base]).sum())} stored differences"
        )


@pytest.mark.parametrize("case", KEY_TRANSLATION_QUICK_CASES, ids=_case_id)
def test_model_exponential_of_absolute_level_is_rejected(
    case: KeyTranslationCase,
) -> None:
    """exp(|s|) instead of exp(s - m): Run A produces non-finite outputs."""
    runs = _model_fixture(case, defect="absolute_exp")
    out_a = runs["extreme"]
    decoded = decode_bits(out_a, case.dtype)
    assert not np.all(
        np.isfinite(decoded)
    ), f"{case.dtype}: absolute-exp defect produced all-finite A"


@pytest.mark.parametrize("case", KEY_TRANSLATION_QUICK_CASES, ids=_case_id)
def test_model_initial_maximum_zero_is_rejected(
    case: KeyTranslationCase,
) -> None:
    """Seeding the running maximum with 0 instead of -1e30: Run A produces
    non-finite outputs."""
    runs = _model_fixture(case, defect="zero_initial_max")
    out_a = runs["extreme"]
    decoded = decode_bits(out_a, case.dtype)
    assert not np.all(
        np.isfinite(decoded)
    ), f"{case.dtype}: zero-initial-max defect produced all-finite A"


@pytest.mark.parametrize("case", KEY_TRANSLATION_QUICK_CASES, ids=_case_id)
def test_model_score_clamp_is_rejected(case: KeyTranslationCase) -> None:
    """Clamping scores to [-16, 16]: the sweep at large factors has stored
    differences against W. Run A passes (the contract says so, since A is
    uniform at zero and the clamp is symmetric)."""
    runs = _model_fixture(case, defect="clamp")
    assert np.array_equal(
        runs["extreme"], runs["zero"]
    ), f"{case.dtype}: A vs Z differ under the clamp defect"
    affected = sum(
        int((runs[f"sweep_{factor}"] != runs["walsh"]).sum())
        for factor in SWEEP_FACTORS
    )
    assert (
        affected > 0
    ), f"{case.dtype}: no sweep run has a stored difference under the clamp"


@pytest.mark.parametrize("case", KEY_TRANSLATION_QUICK_CASES, ids=_case_id)
def test_model_zeroed_common_vector_passes(
    case: KeyTranslationCase,
) -> None:
    """A common vector with some components zeroed is still a common
    translation: Run A must remain bit-equal to Z."""
    pos_q, pos_k = aligned_positions(case)
    q_arr = decode_bits(encode_bits(queries(case, pos_q), case.dtype), case.dtype)
    v_arr = decode_bits(encode_bits(values(case, pos_k), case.dtype), case.dtype)
    k_zero = decode_bits(
        encode_bits(
            keys_from_numerators(case, baseline_key_numerators(pos_k, Baseline.ZERO)),
            case.dtype,
        ),
        case.dtype,
    )
    out_z = _model_output(case, q_arr, k_zero, v_arr)
    sparse = extreme_translation()
    k_num = translated_key_numerators(pos_k, sparse)
    k_full = keys_from_numerators(case, k_num)
    k_sparse = k_full.copy()
    k_sparse[:, :, :, 2::2] = k_zero[:, :, :, 2::2]
    k_arr = decode_bits(encode_bits(k_sparse, case.dtype), case.dtype)
    out_sparse = _model_output(case, q_arr, k_arr, v_arr)
    assert np.array_equal(out_sparse, out_z), (
        f"{case.dtype}: zeroed-component common vector differs from Z by "
        f"{int((out_sparse != out_z).sum())} stored elements"
    )


@pytest.mark.parametrize("case", KEY_TRANSLATION_QUICK_CASES, ids=_case_id)
def test_model_scale_folded_into_q_is_not_detected(
    case: KeyTranslationCase,
) -> None:
    """Scale folded into Q is invisible to the relation: no stored difference
    on any launch. The contract says this is a premise the IR check
    establishes, not a defect the relation rejects."""
    correct = _model_fixture(case)
    prescaled = _model_fixture(case, defect="prescaled_q")
    for name in correct:
        assert np.array_equal(correct[name], prescaled[name]), (
            f"{case.dtype} {name}: prescaled_q defect has "
            f"{int((correct[name] != prescaled[name]).sum())} stored differences"
        )
