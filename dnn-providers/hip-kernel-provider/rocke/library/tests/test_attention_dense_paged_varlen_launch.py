# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host checks of a paged varlen dense launch (packed Q + ``cu_seqlens_q`` over a
paged K/V cache), on host-only array stand-ins: no torch or GPU needed."""

import dataclasses
import importlib
from unittest import mock

import pytest
from kernels.common._attention_dense_varlen import (
    check_bottom_right_lengths,
    sequence_lengths,
)

from ._dense_paged_stand_ins import int32_table, paged_cache

_ARCHES = ("gfx942", "gfx950")
_B, _SQ, _HQ, _HKV, _D, _BS, _NB = 3, 1000, 16, 4, 128, 16, 128
_GARBAGE = 0x7FFF_FFFF
# Sequence lengths 1000, 17 and 0: a partial last page, a partial page and tile
# and an empty sequence. The table is as wide as the longest sequence needs; the
# columns past each sequence's own pages hold garbage the kernel never reads.
_LENS = [1000, 17, 0]
_CU = [0, 1000, 1017, 1017]
_TOTAL = _CU[-1]
_WIDTH = -(-_SQ // _BS)
_TABLE = [
    list(range(_WIDTH)),
    [_WIDTH, _WIDTH + 1] + [_GARBAGE] * (_WIDTH - 2),
    [_GARBAGE] * _WIDTH,
]
_SENTINEL = RuntimeError("reached-compile")


def _module(arch):
    return importlib.import_module(f"kernels.{arch}.attention_dense")


def _spec(arch, i64=False):
    ad = _module(arch)
    spec_cls = getattr(ad, "Gfx942AttentionDenseSpec", None) or ad.AttentionDenseSpec
    return spec_cls(
        batch=_B,
        seqlen_q=_SQ,
        seqlen_kv=_SQ,
        num_query_heads=_HQ,
        num_kv_heads=_HKV,
        head_size=_D,
        causal=True,
        dtype="fp16",
        varlen=True,
        paged=True,
        block_size=_BS,
        num_kv_blocks=_NB,
        use_i64_kv_addr=i64,
    )


def _inputs(**overrides):
    cache = paged_cache((_NB, _BS, _HKV, _D))
    packed = paged_cache((_TOTAL, _HQ, _D))
    call = dict(
        q=packed,
        k=cache,
        v=cache,
        out=packed,
        scale=1.0,
        block_tables=int32_table([list(row) for row in _TABLE]),
        kv_lens=int32_table(list(_LENS)),
        cu_seqlens_q=int32_table(list(_CU)),
    )
    call.update(overrides)
    return call


def _launch(arch, spec=None, i64=False, **kw):
    """Run the launcher up to compile; a launch that passes every check raises the
    compile sentinel."""
    ad = _module(arch)
    with mock.patch.dict(ad._DENSE_LAUNCHER_CACHE, clear=True), mock.patch(
        "rocke.helpers.compile.compile_kernel", side_effect=_SENTINEL
    ):
        ad.run_attention_dense_torch(spec=spec or _spec(arch, i64), **kw)


def _assert_reaches_compile(arch, **kw):
    with pytest.raises(RuntimeError) as err:
        _launch(arch, **kw)
    assert err.value is _SENTINEL


# The structural and value rules are one code path for both addressing widths; only
# the launch that reaches compile builds the width-specific resources.
_I64 = pytest.mark.parametrize("i64", [False, True], ids=["i32", "i64"])


@_I64
@pytest.mark.parametrize("arch", _ARCHES)
def test_valid_launch_reaches_compile(arch, i64):
    """Ragged lengths, an empty sequence and garbage in unused table columns."""
    _assert_reaches_compile(arch, i64=i64, **_inputs())


_STRUCTURAL = [
    ("missing_cu", dict(cu_seqlens_q=None), "requires cu_seqlens_q"),
    (
        "cu_seqlens_kv",
        dict(cu_seqlens_kv=int32_table(list(_CU))),
        "cu_seqlens_kv must not",
    ),
    ("cu_shape", dict(cu_seqlens_q=int32_table(_CU[:-1])), "cu_seqlens_q shape"),
    (
        "cu_dtype",
        dict(cu_seqlens_q=int32_table(list(_CU), dtype="i64")),
        "cu_seqlens_q dtype",
    ),
    (
        "cu_host",
        dict(cu_seqlens_q=int32_table(list(_CU), device=None)),
        "cu_seqlens_q must be a GPU array",
    ),
    (
        "cu_device",
        dict(cu_seqlens_q=int32_table(list(_CU), device=1)),
        "cu_seqlens_q must be on the K/V device",
    ),
    (
        "cu_stride",
        dict(cu_seqlens_q=int32_table(list(_CU), inner_stride=2)),
        "cu_seqlens_q innermost stride",
    ),
    (
        "table_transposed",
        dict(block_tables=int32_table(_TABLE, inner_stride=_B, row_stride=1)),
        "block_tables innermost stride",
    ),
    (
        "table_rows_overlap",
        dict(block_tables=int32_table(_TABLE, row_stride=_WIDTH - 1)),
        "row stride .* must be non-overlapping",
    ),
    (
        # The last row starts past the i32 element index of the table.
        "table_rows_past_i32",
        dict(block_tables=int32_table(_TABLE, row_stride=1 << 30)),
        "does not fit int32",
    ),
    (
        "q_unpacked",
        dict(q=paged_cache((1, _TOTAL, _HQ, _D))),
        "q shape",
    ),
    (
        "q_past_maxima",
        dict(q=paged_cache((_B * _SQ + 1, _HQ, _D))),
        "q shape",
    ),
    ("out_shape", dict(out=paged_cache((_TOTAL + 1, _HQ, _D))), "out shape"),
    (
        "q_strided",
        dict(q=paged_cache((_TOTAL, _HQ, _D), contiguous=False)),
        "q must be contiguous",
    ),
    (
        "out_device",
        dict(out=paged_cache((_TOTAL, _HQ, _D), device=1)),
        "out must be on the K/V device",
    ),
]


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize(
    "overrides,error",
    [pytest.param(o, e, id=i) for i, o, e in _STRUCTURAL],
)
def test_structural_rules_hold_without_value_validation(arch, overrides, error):
    with pytest.raises(ValueError, match=error):
        _launch(arch, **_inputs(**overrides), validate_paged=False)


def _bad_table():
    table = [list(row) for row in _TABLE]
    table[1][1] = _NB  # the second (last used) page of sequence 1
    return int32_table(table)


_VALUES = [
    (
        "cu_start",
        dict(cu_seqlens_q=int32_table([1, 1000, 1017, 1017])),
        r"cu_seqlens_q\[0\]=1, expected 0",
    ),
    (
        "cu_end",
        dict(cu_seqlens_q=int32_table([0, 1000, 1017, 1016])),
        r"cu_seqlens_q\[3\]=1016, expected the packed tensor's token count 1017",
    ),
    (
        "cu_decreasing",
        dict(cu_seqlens_q=int32_table([0, 600, 500, 1017])),
        r"cu_seqlens_q\[2\]=500, expected at least cu_seqlens_q\[1\]=600",
    ),
    (
        "q_len_past_seqlen_q",
        dict(cu_seqlens_q=int32_table([0, 1001, 1001, 1017])),
        r"cu_seqlens_q lengths\[0\]=1001, expected at most seqlen_q=1000",
    ),
    (
        "kv_len_past_seqlen_kv",
        dict(kv_lens=int32_table([1001, 17, 0])),
        r"kv_lens\[0\]=1001 outside",
    ),
    (
        "kv_len_negative",
        dict(kv_lens=int32_table([1000, 17, -1])),
        r"kv_lens\[2\]=-1 outside",
    ),
    ("used_block_id", dict(block_tables=_bad_table()), f"block id {_NB} outside"),
]


@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize(
    "overrides,error",
    [pytest.param(o, e, id=i) for i, o, e in _VALUES],
)
def test_value_rules_are_checked_and_skippable(arch, overrides, error):
    with pytest.raises(ValueError, match=error):
        _launch(arch, **_inputs(**overrides))
    # validate_paged=False skips the synchronized content checks only.
    _assert_reaches_compile(arch, **_inputs(**overrides), validate_paged=False)


@pytest.mark.parametrize("arch", _ARCHES)
def test_one_host_copy_per_array(arch):
    """The value checks synchronize once per metadata array, not per sequence."""
    from rocke.runtime import device_array

    with mock.patch.object(
        device_array, "host_values", wraps=device_array.host_values
    ) as copies:
        _assert_reaches_compile(arch, **_inputs())
    assert copies.call_count == 3  # block_tables, kv_lens, cu_seqlens_q


@pytest.mark.parametrize("arch", _ARCHES)
def test_single_sequence_spec_refuses_cu_seqlens(arch):
    """The single-sequence paged kernel has no cu_seqlens_q parameter."""
    spec = dataclasses.replace(
        _spec(arch), batch=1, varlen=False, seqlen_q=1024, seqlen_kv=1024
    )
    with pytest.raises(ValueError, match="spec.varlen is False"):
        _launch(
            arch,
            spec=spec,
            **_inputs(
                q=paged_cache((1, 1024, _HQ, _D)),
                out=paged_cache((1, 1024, _HQ, _D)),
                block_tables=int32_table([list(range(64))]),
                kv_lens=int32_table([1024]),
                cu_seqlens_q=int32_table([0, 1024]),
            ),
        )


# Query lengths other than the KV lengths _LENS: bottom-right shifts each
# sequence's diagonal by its own kv_len - q_len.
_BR_CU = [0, 600, 617, 617]


def _packed_inputs(cu=_BR_CU, **overrides):
    packed = paged_cache((cu[-1], _HQ, _D))
    call = dict(q=packed, out=packed, cu_seqlens_q=int32_table(list(cu)))
    call.update(overrides)
    return _inputs(**call)


@pytest.mark.parametrize("arch", _ARCHES)
def test_bottom_right_allows_shorter_queries(arch):
    spec = dataclasses.replace(_spec(arch), causal_bottom_right=True)
    _assert_reaches_compile(arch, spec=spec, **_packed_inputs())


@pytest.mark.parametrize("arch", _ARCHES)
def test_bottom_right_refuses_a_query_longer_than_its_keys(arch):
    spec = dataclasses.replace(_spec(arch), causal_bottom_right=True)
    bad = _packed_inputs(kv_lens=int32_table([1000, 16, 0]))
    with pytest.raises(ValueError, match="sequence 1: q_len=17 > kv_len=16"):
        _launch(arch, spec=spec, **bad)
    _assert_reaches_compile(arch, spec=spec, **bad, validate_paged=False)


# Top-left: every sequence's diagonal starts at its first key, whatever its
# lengths; rows past kv_len + window, and a sequence with no keys, output zeros.
@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize(
    "cu,kv_lens",
    [
        pytest.param(_BR_CU, [1000, 17, 0], id="q_lt_kv"),
        pytest.param([0, 1000, 1017, 1027], [600, 17, 0], id="q_gt_kv_and_no_keys"),
    ],
)
def test_top_left_allows_unequal_lengths(arch, cu, kv_lens):
    _assert_reaches_compile(arch, **_packed_inputs(cu, kv_lens=int32_table(kv_lens)))


def _q_lengths(offsets):
    return sequence_lengths(
        "cu_seqlens_q",
        offsets,
        192,
        maximum=128,
        maximum_name="seqlen_q",
        tile=64,
        tile_name="block_m",
    )


def test_sequence_lengths_of_offsets_that_span_the_tensor():
    assert _q_lengths([0, 64, 64, 192]) == [64, 0, 128]


@pytest.mark.parametrize(
    "offsets,match",
    [
        ([1, 64, 192], r"cu_seqlens_q\[0\]=1, expected 0"),
        (
            [0, 64, 128],
            r"cu_seqlens_q\[2\]=128, expected the packed tensor's token count 192",
        ),
        ([0, 128, 64, 192], "expected at least cu_seqlens_q.1.=128 .non-decreasing"),
        ([0, 192], r"lengths\[0\]=192, expected at most seqlen_q=128"),
        ([0, 32, 192], r"lengths\[0\]=32, expected a multiple of block_m=64"),
    ],
    ids=["start", "end", "decreasing", "past_maximum", "partial_tile"],
)
def test_sequence_lengths_refusals(offsets, match):
    with pytest.raises(ValueError, match=match):
        _q_lengths(offsets)


def test_bottom_right_lengths_refuse_only_a_negative_shift():
    check_bottom_right_lengths([16, 0, 32], [16, 8, 64])
    with pytest.raises(ValueError, match="sequence 2: q_len=33 > kv_len=32"):
        check_bottom_right_lengths([16, 0, 33], [16, 8, 32])


@pytest.mark.parametrize("arch", _ARCHES)
def test_spec_refuses_lse_with_paged_varlen(arch):
    with pytest.raises(ValueError, match="not yet supported with paged varlen"):
        dataclasses.replace(_spec(arch), emit_lse=True)


# The packed-Q rules guard Q/out reads the kernel bounds only by cu_seqlens_q, so
# they hold with the synchronized value checks off too.
_PACKED_Q_REFUSALS = {
    "rank": (dict(q=paged_cache((_TOTAL, _HQ, _D, 1))), "must be packed"),
    "heads": (dict(q=paged_cache((_TOTAL, _HQ + 1, _D))), "must be packed"),
    "head_size": (dict(q=paged_cache((_TOTAL, _HQ, _D * 2))), "must be packed"),
    "total_q": (
        dict(q=paged_cache((_B * _SQ + 1, _HQ, _D))),
        "must be packed",
    ),
    "no_q": (dict(q=None), "needs q and out"),
    "no_out": (dict(out=None), "needs q and out"),
}


@pytest.mark.parametrize("validate_paged", [True, False])
@pytest.mark.parametrize("arch", _ARCHES)
@pytest.mark.parametrize("case", list(_PACKED_Q_REFUSALS))
def test_packed_query_rules_hold_without_value_validation(arch, case, validate_paged):
    overrides, error = _PACKED_Q_REFUSALS[case]
    with pytest.raises(ValueError, match=error):
        _launch(arch, **_inputs(**overrides), validate_paged=validate_paged)
