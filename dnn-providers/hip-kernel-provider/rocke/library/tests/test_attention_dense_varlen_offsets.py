# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Host checks of a packed varlen dense-attention launch's offsets, with or without LSE.

The kernel takes each sequence's bounds from the runtime ``cu_seqlens`` offsets and
bounds its K/V buffer by the end of its own sequence, and the packed body has no
per-sequence tail, so offsets that disagree with the tensors read past the
allocation or into another sequence. Both modes run the same offset rules: the
first offset is 0, the offsets never decrease, the last is the packed tensor's
token count, and every length is a whole number of tiles within the spec maximum.
Without LSE the body also zeroes no keyless row and has no empty-KV path, so the
launcher rejects both instead of returning wrong values; with a sliding window
only the LSE and additive-bias epilogues zero a keyless row. A slot with no
queries may have no keys in every path. The offsets must be on q's device. No
test needs torch or a GPU: the offsets and tensors are host-only array
stand-ins, and the launcher reaches the checks before it compiles anything, so
these run in the CPU attention lane.
"""

from __future__ import annotations

import itertools

import pytest
from rocke.tests.host_arrays import HostArray

import kernels.common.attention_dense_spec as launch_checks
import kernels.gfx950.attention_dense as dense_runner
from kernels.common._attention_dense_varlen import validate_varlen_offsets
from kernels.common.attention_dense_spec import DENSE_TILE_GEOMETRIES
from kernels.gfx950.attention_dense import (
    Gfx950AttentionDenseSpec,
    run_attention_dense_torch,
)

_BLOCK_M = int(DENSE_TILE_GEOMETRIES["default"]["block_m"])
_BLOCK_N = int(DENSE_TILE_GEOMETRIES["default"]["block_n"])
# The HIP device the stand-ins claim to live on.
_DEVICE = 0

# The paths the check serves: the plain launch, LSE on, and the additive bias
# (alone and with LSE). The empty-KV and idle-slot rules hold in all of them.
_PATHS = {
    "plain": {},
    "lse": {"emit_lse": True},
    "bias": {"use_additive_bias": True},
    "bias_lse": {"use_additive_bias": True, "emit_lse": True},
}


def _spec(**over) -> Gfx950AttentionDenseSpec:
    kw = {
        "batch": 2,
        "seqlen_q": 512,
        "seqlen_kv": 256,
        "num_query_heads": 4,
        "num_kv_heads": 1,
        "head_size": 128,
        "causal": True,
        "dtype": "bf16",
        "block_m": _BLOCK_M,
        "block_n": _BLOCK_N,
        "varlen": True,
    }
    kw.update(over)
    return Gfx950AttentionDenseSpec(**kw)


def _offsets(*lengths, dtype="i32", device=_DEVICE):
    """A host-only ``cu_seqlens`` array: ``[0, *running sums of lengths]``."""
    values = [0, *itertools.accumulate(lengths)]
    return HostArray((len(values),), dtype, values=values, device=device)


def _check(spec, cu_q, cu_kv):
    """The offset check, with the token counts the offsets claim to span."""
    validate_varlen_offsets(
        spec,
        cu_q,
        cu_kv,
        q_tokens=int(cu_q.values()[-1]),
        kv_tokens=int(cu_kv.values()[-1]),
        device=_DEVICE,
    )


@pytest.mark.parametrize("emit_lse", [False, True])
def test_accepts_nonempty_tile_aligned_sequences(emit_lse):
    _check(
        _spec(emit_lse=emit_lse),
        _offsets(_BLOCK_M, 2 * _BLOCK_M),
        _offsets(_BLOCK_N, 2 * _BLOCK_N),
    )


def test_no_window_allows_q_longer_than_kv():
    """Top-left causal rows past kv_len still see every key, so none is keyless."""
    _check(_spec(), _offsets(512, 256), _offsets(256, 256))


def test_bottom_right_accepts_queries_up_to_their_keys():
    """Bottom-right shifts each diagonal by kv_len - q_len, which may be zero."""
    spec = _spec(seqlen_q=256, seqlen_kv=512, causal_bottom_right=True)
    _check(spec, _offsets(256, 256), _offsets(512, 256))


@pytest.mark.parametrize("use_sinks", [False, True])
def test_bottom_right_rejects_a_query_longer_than_its_keys(use_sinks):
    spec = _spec(
        seqlen_q=256, seqlen_kv=512, causal_bottom_right=True, use_sinks=use_sinks
    )
    with pytest.raises(ValueError, match="sequence 1: q_len=256 > kv_len=128"):
        _check(spec, _offsets(256, 256), _offsets(512, 128))


def test_window_accepts_sequences_that_all_keep_a_key():
    """q_len - kv_len = W - block_n < W: the last row still sees a key."""
    window = 2 * _BLOCK_N
    _check(
        _spec(sliding_window=window),
        _offsets(256, 256),
        _offsets(256, 256 - window + _BLOCK_N),
    )


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("kv_lengths", [(256, 0), (0, 256)])
def test_rejects_an_empty_kv_sequence_that_has_queries(path, kv_lengths):
    """The prologue scores KV tile 0 of every sequence: for an empty one that is the
    next sequence's keys (or K/V past the packed tensor, for the last). Without LSE
    the refusal is a NotImplementedError; with LSE it is a ValueError."""
    spec = _spec(**_PATHS[path])
    if spec.emit_lse:
        with pytest.raises(
            ValueError, match=r"cu_seqlens_kv lengths\[\d\]=0, expected a nonempty"
        ):
            _check(spec, _offsets(256, 256), _offsets(*kv_lengths))
    else:
        with pytest.raises(NotImplementedError, match="must be nonempty"):
            _check(spec, _offsets(256, 256), _offsets(*kv_lengths))


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize(
    "q_lengths,kv_lengths",
    [((256, 0), (256, 0)), ((0, 256), (0, 256)), ((0, 0), (0, 0))],
    ids=["last-slot-idle", "first-slot-idle", "all-idle"],
)
def test_accepts_an_idle_slot_with_no_queries_and_no_keys(path, q_lengths, kv_lengths):
    """The packed body returns on ``q-block start >= seqlen_q`` before it loads K/V,
    so a slot with q_len 0 never reads its (empty) keys: accepted with LSE and the
    bias too, though they refuse every other empty KV sequence."""
    _check(_spec(**_PATHS[path]), _offsets(*q_lengths), _offsets(*kv_lengths))


@pytest.mark.parametrize("windowed", [False, True], ids=["empty_kv", "window"])
def test_sinks_accept_keyless_rows(windowed):
    """The sink seeds each row's softmax (SEM-010), so a keyless row comes out as
    0: the refusals of the plain launch do not apply."""
    window = 2 * _BLOCK_N
    if windowed:
        spec = _spec(use_sinks=True, sliding_window=window)
        _check(spec, _offsets(256, 256), _offsets(256, 256 - window))
    else:
        _check(_spec(use_sinks=True), _offsets(256, 256), _offsets(256, 0))


def test_window_rejects_a_sequence_that_leaves_rows_without_a_key():
    """The second sequence has q_len - kv_len = W: its last row sees no key."""
    window = 2 * _BLOCK_N
    with pytest.raises(NotImplementedError, match="no key"):
        _check(
            _spec(sliding_window=window),
            _offsets(256, 256),
            _offsets(256, 256 - window),
        )


@pytest.mark.parametrize("path", ["lse", "bias", "bias_lse"])
def test_window_keyless_rows_are_served_where_the_epilogue_zeroes_them(path):
    """The LSE and bias epilogues zero a keyless row, so the offsets the plain launch
    refuses above are fine there."""
    window = 2 * _BLOCK_N
    _check(
        _spec(sliding_window=window, **_PATHS[path]),
        _offsets(256, 256),
        _offsets(256, 256 - window),
    )


@pytest.mark.parametrize("name", ["cu_seqlens_q", "cu_seqlens_kv"])
def test_rejects_offsets_on_another_device(name):
    """The kernel dereferences the offsets, so they must be on q's device."""
    arrays = {"cu_seqlens_q": _offsets(256, 256), "cu_seqlens_kv": _offsets(256, 256)}
    arrays[name] = _offsets(256, 256, device=_DEVICE + 1)
    with pytest.raises(
        ValueError,
        match=rf"^attention_dense launch failed - {name}\.device={_DEVICE + 1}, "
        rf"expected q's device {_DEVICE}$",
    ):
        _check(_spec(), arrays["cu_seqlens_q"], arrays["cu_seqlens_kv"])


def _malformed(case: str, tile: int) -> tuple[tuple[int, ...], int, str]:
    """One malformed offset array over a ``tile``-sized grid: its values, the
    token count of its packed tensor, and the refusal's detail."""
    return {
        "nonzero_first_offset": (
            (tile, 2 * tile, 3 * tile),
            3 * tile,
            rf"\[0\]={tile}, expected 0",
        ),
        "decreasing": (
            (0, 2 * tile, tile),
            tile,
            rf"\[2\]={tile}, expected at least .*\[1\]={2 * tile}",
        ),
        "last_offset_past_tokens": (
            (0, tile, 2 * tile),
            tile,
            rf"\[2\]={2 * tile}, expected the packed tensor's token count {tile}",
        ),
        "last_offset_short_of_tokens": (
            (0, tile, 2 * tile),
            3 * tile,
            rf"\[2\]={2 * tile}, expected the packed tensor's token count {3 * tile}",
        ),
        "partial_tile": (
            (0, tile + 1, 2 * tile),
            2 * tile,
            rf"lengths\[0\]={tile + 1}, expected a multiple of",
        ),
    }[case]


@pytest.mark.parametrize("emit_lse", [False, True])
@pytest.mark.parametrize("which", ["cu_seqlens_q", "cu_seqlens_kv"])
@pytest.mark.parametrize(
    "case",
    [
        "nonzero_first_offset",
        "decreasing",
        "last_offset_past_tokens",
        "last_offset_short_of_tokens",
        "partial_tile",
    ],
)
def test_rejects_malformed_offsets_with_and_without_lse(case, which, emit_lse):
    """The no-LSE path runs the offset rules the LSE path does: a nonzero first
    offset, a decrease, a last offset other than the packed tensor's token count,
    and a partial tile are each refused, for the query and the K/V offsets."""
    spec = _spec(seqlen_q=2 * _BLOCK_M, seqlen_kv=2 * _BLOCK_N, emit_lse=emit_lse)
    tile = _BLOCK_M if which == "cu_seqlens_q" else _BLOCK_N
    values, tokens, detail = _malformed(case, tile)
    bad = HostArray((len(values),), "i32", values=list(values))
    arrays = {"cu_seqlens_q": _offsets(_BLOCK_M, _BLOCK_M)}
    arrays["cu_seqlens_kv"] = _offsets(_BLOCK_N, _BLOCK_N)
    counts = {"cu_seqlens_q": 2 * _BLOCK_M, "cu_seqlens_kv": 2 * _BLOCK_N}
    arrays[which], counts[which] = bad, tokens
    with pytest.raises(
        ValueError, match=rf"^attention_dense launch failed - {which}.*{detail}"
    ):
        validate_varlen_offsets(
            spec,
            arrays["cu_seqlens_q"],
            arrays["cu_seqlens_kv"],
            q_tokens=counts["cu_seqlens_q"],
            kv_tokens=counts["cu_seqlens_kv"],
            device=_DEVICE,
        )


@pytest.mark.parametrize("emit_lse", [False, True])
def test_rejects_a_sequence_longer_than_the_spec_maximum(emit_lse):
    with pytest.raises(
        ValueError, match=r"lengths\[0\]=512, expected at most seqlen_kv=256"
    ):
        _check(_spec(emit_lse=emit_lse), _offsets(256, 256), _offsets(512, 256))


@pytest.mark.parametrize(
    "q_lengths,kv_lengths", [((256,), (256, 256)), ((256, 256), (256,))]
)
def test_rejects_offsets_of_the_wrong_length(q_lengths, kv_lengths):
    with pytest.raises(
        ValueError, match=r"\.shape=\(2,\), expected \(batch\+1,\)=\(3,\)"
    ):
        _check(_spec(), _offsets(*q_lengths), _offsets(*kv_lengths))


def test_rejects_offsets_that_are_not_int32():
    with pytest.raises(ValueError, match=r"cu_seqlens_q\.dtype='i64', expected 'i32'"):
        _check(_spec(), _offsets(256, 256, dtype="i64"), _offsets(256, 256))


def _packed(tokens, heads, head_size=128):
    return HostArray((tokens, heads, head_size), "bf16")


def _launch(spec, cu_seqlens_q, cu_seqlens_kv, *, q_tokens, kv_tokens, **kw):
    """The public launcher on host-only stand-ins; it raises in its host checks,
    before it compiles or launches anything."""
    run_attention_dense_torch(
        spec=spec,
        q=_packed(q_tokens, spec.num_query_heads),
        k=_packed(kv_tokens, spec.num_kv_heads),
        v=_packed(kv_tokens, spec.num_kv_heads),
        out=_packed(q_tokens, spec.num_query_heads),
        scale=0.1,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_kv=cu_seqlens_kv,
        **kw,
    )


def test_launcher_runs_the_check_when_lse_is_off():
    """The public launcher reaches the check before it touches the device."""
    with pytest.raises(NotImplementedError, match="must be nonempty"):
        _launch(
            _spec(seqlen_q=256, seqlen_kv=256),
            _offsets(256, 256),
            _offsets(256, 0),
            q_tokens=512,
            kv_tokens=256,
        )


def test_launcher_rejects_a_last_kv_offset_past_the_kv_tokens_without_lse():
    """Offsets that claim more keys than k/v hold would read past the allocation."""
    with pytest.raises(ValueError, match=r"cu_seqlens_kv\[2\]=512, expected"):
        _launch(
            _spec(seqlen_q=256, seqlen_kv=256),
            _offsets(256, 256),
            _offsets(256, 256),
            q_tokens=512,
            kv_tokens=256,
        )


def test_launcher_refuses_a_bottom_right_query_longer_than_its_keys():
    """The packed (non-paged) body shifts each diagonal by kv_len - q_len and
    divides that shift by the tile size, which rounds a negative shift toward
    zero: the row would see keys past its diagonal, so the launch is refused."""
    with pytest.raises(ValueError, match="sequence 1: q_len=256 > kv_len=128"):
        _launch(
            _spec(seqlen_q=256, seqlen_kv=512, causal_bottom_right=True),
            _offsets(256, 256),
            _offsets(512, 128),
            q_tokens=512,
            kv_tokens=640,
        )


@pytest.mark.parametrize(
    "q_lengths", [(200, 256), (512, -256)], ids=["not-tile-aligned", "decreasing"]
)
def test_default_launch_refuses_malformed_q_offsets(q_lengths):
    """Without the opt-out the launcher refuses offsets the kernel would follow
    out of the sequence's rows."""
    with pytest.raises(ValueError, match="cu_seqlens_q"):
        _launch(
            _spec(),
            _offsets(*q_lengths),
            _offsets(256, 256),
            q_tokens=sum(q_lengths),
            kv_tokens=512,
        )


def test_skip_flag_must_be_a_bool():
    with pytest.raises(
        ValueError, match=r"unsafe_skip_varlen_validation=1, expected a bool"
    ):
        _launch(
            _spec(),
            _offsets(256, 256),
            _offsets(256, 256),
            q_tokens=512,
            kv_tokens=512,
            unsafe_skip_varlen_validation=1,
        )


class _LaunchStopped(Exception):
    """Raised in place of the launcher's step after its host checks."""


@pytest.fixture
def offset_checks(monkeypatch):
    """Each offsets check a launch makes, recorded and then run for real.

    The launcher's step after its host checks (the stride admission) is replaced
    by one that raises :class:`_LaunchStopped`, so no kernel is built or run."""
    calls = []

    def record_and_check(*args, **kwargs):
        calls.append((args, kwargs))
        validate_varlen_offsets(*args, **kwargs)

    def stop(*args, **kwargs):
        raise _LaunchStopped

    monkeypatch.setattr(launch_checks, "validate_varlen_offsets", record_and_check)
    monkeypatch.setattr(dense_runner, "admit_dense_launch_strides", stop)
    return calls


def _path_operands(spec, q_tokens):
    """The LSE buffer and additive bias a launch on ``spec``'s path takes."""
    operands = {}
    if spec.emit_lse:
        operands["lse"] = HostArray((q_tokens, spec.num_query_heads, 1), "fp32")
    if spec.use_additive_bias:
        operands["additive_bias"] = HostArray((1, 1, 1, spec.seqlen_kv), "fp32")
    return operands


def test_a_malformed_tensor_outranks_an_unimplemented_sequence():
    """A malformed offsets array is a caller bug (ValueError), whatever the other
    one says: here the K/V offsets also hold an empty sequence with queries, which
    alone would be a NotImplementedError."""
    with pytest.raises(
        ValueError, match=r"cu_seqlens_q lengths\[0\]=200, expected a multiple of"
    ):
        _check(_spec(), _offsets(200, 256), _offsets(0, 256))


@pytest.mark.parametrize("path", _PATHS)
def test_launcher_lets_an_idle_slot_past_the_check(path, offset_checks):
    """A slot with no queries and no keys passes every host check of the launch,
    on every path, and its offsets are checked once."""
    spec = _spec(seqlen_q=256, seqlen_kv=256, **_PATHS[path])
    cu_q, cu_kv = _offsets(256, 0), _offsets(256, 0)
    with pytest.raises(_LaunchStopped):
        _launch(
            spec,
            cu_q,
            cu_kv,
            q_tokens=256,
            kv_tokens=256,
            **_path_operands(spec, 256),
        )
    assert offset_checks == [
        ((spec, cu_q, cu_kv), {"q_tokens": 256, "kv_tokens": 256, "device": _DEVICE})
    ]


@pytest.mark.parametrize("path", _PATHS)
@pytest.mark.parametrize("validate", [True, False])
def test_launcher_skips_the_check_only_when_nothing_depends_on_it(
    validate, path, offset_checks
):
    """``unsafe_skip_varlen_validation=True`` skips the host check (it reads the offsets, a device
    sync) of a plain launch only. The LSE contract depends on the offsets, and an
    additive bias is loaded unmasked by in-sequence position, so with either the
    check runs whatever the flag says. A launch checks its offsets at most once."""
    spec = _spec(seqlen_q=256, seqlen_kv=256, **_PATHS[path])
    cu_q, cu_kv = _offsets(256, 256), _offsets(256, 256)
    with pytest.raises(_LaunchStopped):
        _launch(
            spec,
            cu_q,
            cu_kv,
            q_tokens=512,
            kv_tokens=512,
            unsafe_skip_varlen_validation=not validate,
            **_path_operands(spec, 512),
        )
    checked = validate or spec.emit_lse or spec.use_additive_bias
    expected = [
        ((spec, cu_q, cu_kv), {"q_tokens": 512, "kv_tokens": 512, "device": _DEVICE})
    ]
    assert offset_checks == (expected if checked else [])
