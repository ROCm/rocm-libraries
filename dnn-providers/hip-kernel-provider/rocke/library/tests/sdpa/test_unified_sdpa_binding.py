# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The unified SDPA binding's data movement.

The kernel is replaced by a stand-in that reads only what the binding hands
it -- packed Q, the paged K/V cache through its block table, ``cu_seqlens_q``
and ``seqused_k`` -- and computes attention with ``sdpa_reference`` using the
request's band and scale. Comparing the scattered-back O and LSE with the
case-table oracle then checks packing, paging, lengths and write-back for
every layout and length mode. The arrays are rocKE ``DeviceArray`` s, so the
binding's copies run on the current GPU, whatever its arch; no kernel is
built. The kernels themselves are checked by ``test_unified_sdpa_numeric.py``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from rocke.numeric.sdpa_reference import hipdnn_left_to_window, sdpa_reference
from rocke.numeric.storage import encode
from rocke.runtime.device_array import (
    DeviceArray,
    array_info,
    host_values,
    strided_view,
)
from rocke.tests.gpu import current_device_arch

from dispatch.sdpa.bind_unified import (
    _LaunchPlan,
    sdpa_unified_admits,
    sdpa_unified_bind,
)
from tests.sdpa import cases as C
from tests.sdpa import helpers as H
from tests.sdpa.binding_harness import (
    AliasArray,
    bind_tensors,
    created_stream,
    host_float64,
    outputs,
    strided_array,
    write_values,
)
from tests.sdpa.request_bridge import request_from_case
from tests.sdpa.request_cases import (
    bhsd,
    explicit_dropout,
    make_request,
    packed,
    ragged_offset,
    seeded_dropout,
)

# The arch the requests are admitted for; the copies run on any GPU.
ARCH = "gfx950"

pytestmark = pytest.mark.gpu


@pytest.fixture(autouse=True)
def _skip_without_a_gpu():
    current_device_arch()


def _ints(values, dtype=np.int32) -> DeviceArray:
    return DeviceArray(np.asarray(values, dtype))


def fake_kernel(plan, req):
    """Attention over exactly the tensors the binding prepared."""
    kt = plan.kernel_tensors()
    used = host_values(kt["seqused_k"]).tolist()
    table = host_values(kt["block_table"])
    k_cache, v_cache = host_float64(kt["k"]), host_float64(kt["v"])

    def tokens(cache, b, n):
        return cache[table[b]].reshape(-1, *cache.shape[2:])[:n]

    bias = None
    if plan.bias is not None:
        args = plan.bias.kernel_args()
        db, dh, dq, _ = array_info(plan.bias.src).shape
        bias = host_float64(
            strided_view(
                args["additive_bias"],
                (db, dh, dq, req.s_kv),
                (
                    args["additive_bias_batch_stride"],
                    args["additive_bias_head_stride"],
                    args["additive_bias_sq_stride"],
                    1,
                ),
            )
        )
    o, lse = sdpa_reference(
        host_float64(kt["q"]),
        np.concatenate([tokens(k_cache, b, n) for b, n in enumerate(used)]),
        np.concatenate([tokens(v_cache, b, n) for b, n in enumerate(used)]),
        scale=float(req.scale),
        bias=bias,
        left_bound=hipdnn_left_to_window(req.left_bound),
        right_bound=req.right_bound,
        top_left=req.diagonal == "top_left",
        q_offsets=host_values(kt["cu_seqlens_q"]),
        kv_offsets=np.concatenate([[0], np.cumsum(used)]),
    )
    write_values(kt["out"], o)
    if plan.lse is not None:
        write_values(plan.lse, lse[..., None])


_CASES = [
    c
    for c in C.all_cases()
    if ARCH in c.archs
    and ("smoke" in c.tags or "full" in c.tags)
    and c.cost <= 5e6
    and sdpa_unified_admits(request_from_case(c, ARCH))[0]
]


def test_the_table_covers_every_layout_and_length_mode():
    assert {c.length_mode for c in _CASES} == set(H.LENGTH_MODES)
    assert {c.layout for c in _CASES} >= {"bhsd", "bshd", "thd"}
    assert any(c.emit_lse for c in _CASES)


@pytest.mark.parametrize("case", _CASES, ids=[c.id for c in _CASES])
def test_binding_moves_data_faithfully(case):
    req = request_from_case(case, ARCH)
    inputs = H.materialize(case)
    tensors = bind_tensors(case, H.to_device_arrays(inputs), req)

    plan = _LaunchPlan(req, tensors)
    plan.pack()
    fake_kernel(plan, req)
    plan.unpack()

    o, lse = outputs(case, tensors, req)
    assert H.compare(case, o, lse, H.evaluate(inputs)) == []


@pytest.mark.parametrize("layout,inplace", [(None, True), (bhsd, False)])
def test_packed_bshd_q_and_o_are_used_in_place(layout, inplace):
    req = make_request(d=64, **({"layout": layout} if layout else {}))
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    plan = _LaunchPlan(req, tensors)
    assert plan.q_inplace is inplace and plan.o_inplace is inplace
    if inplace:
        assert plan.q_packed.data_ptr() == tensors["q"].data_ptr()


def test_misaligned_packed_bshd_q_and_o_fall_back_to_a_workspace_copy():
    """The gfx942/gfx950 tiled 2D kernels declare ``query_ptr`` / ``output_ptr``
    with ``align=16``. A packed-BSHD Q/O view that is contiguous but starts at
    an unaligned element must not be handed to the kernel in place -- it has
    to copy through the allocated workspace instead, as the dense twin's
    ``_DensePlan`` already does for its BSHD views."""
    req = make_request(d=64)
    tensors = {
        n: strided_array(getattr(req, n), misaligned=True) for n in ("q", "k", "v", "o")
    }
    plan = _LaunchPlan(req, tensors)
    assert plan.q_inplace is False and plan.o_inplace is False
    assert plan.q_packed.data_ptr() % 16 == 0
    assert plan.o_packed.data_ptr() % 16 == 0


def test_padded_rows_are_zero_and_neg_inf():
    req = replace(
        make_request(d=64, s_q=1, s_kv=16),
        padding_mask=True,
        seq_len_q=packed((2, 1, 1, 1), "int32"),
        seq_len_kv=packed((2, 1, 1, 1), "int32"),
        stats=packed((2, 4, 1, 1), "fp32"),
    )
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v")}
    tensors.update(
        o=strided_array(req.o, values=7.0),
        seq_len_q=_ints([1, 0]).view((2, 1, 1, 1)),
        seq_len_kv=_ints([16, 16]).view((2, 1, 1, 1)),
        stats=DeviceArray(np.full((2, 4, 1, 1), 7.0, np.float32)),
    )
    plan = _LaunchPlan(req, tensors)
    assert plan.cu == [0, 1, 1]
    plan.pack()
    fake_kernel(plan, req)
    plan.unpack()
    stats = host_values(tensors["stats"])
    assert np.all(host_float64(tensors["o"])[1] == 0)
    assert np.all(np.isneginf(stats[1]))
    assert np.all(np.isfinite(stats[0]))


# seq_len_q / seq_len_kv become cu_seqlens_q / seqused_k, which bound the
# kernel's Q and K/V reads on the device; a bad value must be refused at bind.
# The range/count/dtype rule itself is ``validate_lengths``'s (shared with
# ``sdpa_seqlens`` / ``sdpa_cu_seqlens``, covered with no GPU in
# ``tests/test_sdpa_seqlen.py``); these pin that ``sdpa_unified_bind`` reaches
# it before any kernel launch.
_BAD_LENGTHS = [
    ("seq_len_q", [2, 1], r"seq_len_q: every length must satisfy 0 <= len <= 1"),
    ("seq_len_q", [-1, 1], "seq_len_q: every length must be >= 0"),
    ("seq_len_q", [1, 1, 1], "seq_len_q: expected 2 per-batch lengths, got 3"),
    ("seq_len_kv", [17, 16], r"seq_len_kv: every length must satisfy 0 <= len <= 16"),
    ("seq_len_kv", [-1, 16], "seq_len_kv: every length must be >= 0"),
    ("seq_len_kv", [16], "seq_len_kv: expected 2 per-batch lengths, got 1"),
]


@pytest.mark.parametrize(
    "key,values,match", _BAD_LENGTHS, ids=[f"{k}={v}" for k, v, _ in _BAD_LENGTHS]
)
def test_invalid_seq_len_is_refused_before_launch(key, values, match):
    req = replace(
        make_request(d=64, s_q=1, s_kv=16),
        padding_mask=True,
        seq_len_q=packed((2, 1, 1, 1), "int32"),
        seq_len_kv=packed((2, 1, 1, 1), "int32"),
    )
    assert sdpa_unified_admits(req)[0]
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["seq_len_q"] = _ints([1, 1])
    tensors["seq_len_kv"] = _ints([16, 16])
    tensors[key] = _ints(values)
    with pytest.raises(ValueError, match=match):
        sdpa_unified_bind(req, tensors)


def test_float_seq_len_is_refused_not_truncated():
    # [1.5, 1.0] truncates to the valid [1, 1]; the binding must refuse the
    # float32 tensor instead of launching on the truncated lengths.
    req = replace(
        make_request(d=64, s_q=1, s_kv=16),
        padding_mask=True,
        seq_len_q=packed((2, 1, 1, 1), "int32"),
        seq_len_kv=packed((2, 1, 1, 1), "int32"),
    )
    assert sdpa_unified_admits(req)[0]
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["seq_len_q"] = DeviceArray(np.array([1.5, 1.0], np.float32))
    tensors["seq_len_kv"] = _ints([16, 16])
    with pytest.raises(ValueError, match="seq_len_q must be i32"):
        sdpa_unified_bind(req, tensors)


def _ragged_request():
    def ragged(t):
        return replace(
            t,
            ragged_offset=ragged_offset(t.dims[0]),  # int32
            ragged_offset_multiplier=t.strides[2],
        )

    req = make_request(d=64)
    req = replace(req, **{n: ragged(getattr(req, n)) for n in ("q", "k", "v", "o")})
    assert sdpa_unified_admits(req)[0]
    tensors = {
        n: strided_array(packed((getattr(req, n).volume,), "fp16"))
        for n in ("q", "k", "v", "o")
    }
    return req, tensors


@pytest.mark.parametrize(
    "offsets,dtype",
    [
        # Truncate to the valid int32 offsets [0, 4, 8].
        ([0.5, 4.5, 8.5], np.float32),
        # Integer, but not the int32 the request's ragged_offset describes.
        ([0, 4, 8], np.int64),
    ],
    ids=["float32", "int64"],
)
def test_ragged_offsets_of_another_dtype_are_refused(offsets, dtype):
    req, tensors = _ragged_request()
    tensors["ragged_offset_q"] = _ints([0, 4, 8])
    tensors["ragged_offset_k"] = _ints([0, 4, 8])
    _LaunchPlan(req, dict(tensors))  # int32 offsets bind
    tensors["ragged_offset_q"] = DeviceArray(np.array(offsets, dtype))
    with pytest.raises(ValueError, match="q: ragged offsets must be i32"):
        _LaunchPlan(req, tensors)


def test_a_tensor_that_disagrees_with_the_request_is_refused():
    req = make_request(d=64)  # BSHD
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["q"] = strided_array(bhsd(2, 4, 8, 64))  # the request's dims, BHSD strides
    with pytest.raises(ValueError, match="strides"):
        _LaunchPlan(req, tensors)


@pytest.fixture
def current_stream():
    """A real stream that stands in as the current one: the binding queues its
    copies on it."""
    with created_stream() as stream:
        yield stream


def _bind_with_a_fake_launch(monkeypatch, current):
    """``sdpa_unified_bind`` with the current stream faked as ``current`` and
    the kernel replaced by a recorder of the stream it got."""
    from dispatch.attention import bindings
    from dispatch.sdpa import bind_shared
    from kernels.common import attention_unified

    # The real validator builds the kernel; these tests stop at the launch call.
    monkeypatch.setattr(
        bindings, "validate_tuning_attention_tensors", lambda problem, t, **kw: 1
    )
    monkeypatch.setattr(bind_shared, "resolve_stream", lambda s, device=None: current)
    streams = []
    monkeypatch.setattr(
        attention_unified,
        "run_unified_attention_torch",
        lambda **kw: streams.append(kw["stream"]),
    )
    req = make_request(d=64)
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    return sdpa_unified_bind(req, tensors), streams


@pytest.mark.parametrize("named", [None, 0, True], ids=["unset", "zero", "named"])
def test_launch_runs_on_the_current_stream(monkeypatch, current_stream, named):
    """Graph capture names the current stream by handle; that is the stream
    the binding packs on, so it is honored, not refused."""
    binding, streams = _bind_with_a_fake_launch(monkeypatch, current_stream)
    binding.launch(stream=current_stream if named is True else named)
    assert streams == [current_stream]


def test_launch_rejects_a_stream_other_than_the_current_one(
    monkeypatch, current_stream
):
    """Pack and unpack run on the current stream and the workspace belongs to
    it, so launching the kernel alone on another stream would race."""
    binding, streams = _bind_with_a_fake_launch(monkeypatch, current_stream)
    with pytest.raises(NotImplementedError, match="cannot honor stream=123456"):
        binding.launch(stream=123456)
    assert streams == []


def test_launch_rejects_an_unknown_keyword(monkeypatch, current_stream):
    binding, streams = _bind_with_a_fake_launch(monkeypatch, current_stream)
    with pytest.raises(TypeError):
        binding.launch(grid=(1, 1, 1))
    assert streams == []


def test_misaligned_ragged_q_and_o_fall_back_to_a_workspace_copy():
    """The ragged twin of the BSHD test above: contiguous packed rows used in
    place only from a 16-byte-aligned base."""
    req, _ = _ragged_request()
    offsets = {"ragged_offset_q": _ints([0, 4, 8]), "ragged_offset_k": _ints([0, 4, 8])}
    for misaligned in (False, True):
        tensors = {
            n: strided_array(
                packed((getattr(req, n).volume,), "fp16"), misaligned=misaligned
            )
            for n in ("q", "k", "v", "o")
        }
        plan = _LaunchPlan(req, {**tensors, **offsets})
        assert plan.q_inplace is plan.o_inplace is (not misaligned)
        assert plan.q_packed.data_ptr() % 16 == 0
        assert plan.o_packed.data_ptr() % 16 == 0


def test_seq_len_of_another_integer_dtype_is_refused():
    """The request names int32 lengths; int64 ones are refused, not narrowed."""
    req = replace(
        make_request(d=64, s_q=1, s_kv=16),
        padding_mask=True,
        seq_len_q=packed((2, 1, 1, 1), "int32"),
        seq_len_kv=packed((2, 1, 1, 1), "int32"),
    )
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["seq_len_q"] = _ints([1, 1], np.int64)
    tensors["seq_len_kv"] = _ints([16, 16])
    with pytest.raises(ValueError, match="seq_len_q must be i32"):
        _LaunchPlan(req, tensors)


def test_stats_of_another_dtype_are_refused():
    """FP32 stats requested: FP16 ones would get the LSE silently narrowed."""
    req = replace(make_request(d=64), stats=packed((2, 4, 8, 1), "fp32"))
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["stats"] = DeviceArray.zeros(req.stats.dims, "fp16")
    with pytest.raises(ValueError, match="stats must be fp32"):
        _LaunchPlan(req, tensors)


# --- K/V in place --------------------------------------------------------------
#
# Full-length packed K/V already is the identity-table paged cache, so the plan
# hands it to the kernel as is. Anything that would leave a caller's row past a
# sequence's length inside a kernel tile (padding, a partial last page) is
# copied into the zero-filled cache instead: a masked row still reaches P @ V.

_S_KV = 32  # two pages of the default 16-row KV block


def _kv_plan(*, misaligned=False, **overrides):
    req = make_request(d=64, s_kv=_S_KV, **overrides)
    tensors = {
        n: strided_array(getattr(req, n), misaligned=misaligned)
        for n in ("q", "k", "v", "o")
    }
    return req, tensors, _LaunchPlan(req, tensors)


def test_full_length_packed_bshd_k_and_v_are_the_paged_cache():
    req, tensors, plan = _kv_plan()
    assert plan.k_inplace and plan.v_inplace
    assert plan.k_cache.data_ptr() == tensors["k"].data_ptr()
    assert plan.v_cache.data_ptr() == tensors["v"].data_ptr()
    pages = _S_KV // plan.block
    table = host_values(plan.block_table)
    for cache, operand in ((plan.k_cache, tensors["k"]), (plan.v_cache, tensors["v"])):
        cache, operand = host_values(cache), host_values(operand)
        for b in range(req.batch):
            for p in range(pages):
                rows = slice(p * plan.block, (p + 1) * plan.block)
                assert np.array_equal(
                    cache[table[b, p]], operand[b, :, rows].transpose(1, 0, 2)
                )


@pytest.mark.parametrize(
    "why,kw",
    [
        ("bhsd", {"layout": bhsd}),
        ("partial_last_page", {"s_kv": _S_KV + 8}),
        ("misaligned", {"misaligned": True}),
    ],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_k_and_v_are_copied_into_a_zeroed_cache_otherwise(why, kw):
    misaligned = kw.pop("misaligned", False)
    s_kv = kw.pop("s_kv", _S_KV)
    req = make_request(d=64, s_kv=s_kv, **kw)
    tensors = {
        n: strided_array(getattr(req, n), misaligned=misaligned)
        for n in ("q", "k", "v", "o")
    }
    plan = _LaunchPlan(req, tensors)
    assert not plan.k_inplace and not plan.v_inplace
    assert not host_values(plan.k_cache).any()
    assert not host_values(plan.v_cache).any()


def test_padded_k_and_v_are_copied_so_the_tail_reads_zero():
    """With a sequence shorter than S_kv the caller's tail rows would sit in
    the kernel's last tile; poison them and check none reaches the cache."""
    req = replace(
        make_request(d=64, s_kv=_S_KV),
        padding_mask=True,
        seq_len_kv=packed((2, 1, 1, 1), "int32"),
    )
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    for name in ("k", "v"):
        poisoned = host_float64(tensors[name])
        poisoned[:, :, 20:] = np.nan
        write_values(tensors[name], poisoned)
    tensors["seq_len_kv"] = _ints([20, _S_KV]).view((2, 1, 1, 1))
    plan = _LaunchPlan(req, tensors)
    assert not plan.k_inplace and not plan.v_inplace
    plan.pack()
    assert not np.isnan(host_float64(plan.k_cache)[: plan.pages]).any()
    assert not np.isnan(host_float64(plan.v_cache)[: plan.pages]).any()


@pytest.mark.parametrize("lengths,inplace", [((_S_KV, _S_KV), True), ((24, 8), False)])
def test_ragged_k_and_v_are_used_in_place_only_at_full_length(lengths, inplace):
    def ragged(t):
        return replace(
            t,
            ragged_offset=ragged_offset(t.dims[0]),
            ragged_offset_multiplier=t.strides[2],
        )

    req = make_request(d=64, s_q=_S_KV, s_kv=_S_KV)
    req = replace(req, **{n: ragged(getattr(req, n)) for n in ("q", "k", "v", "o")})
    starts = [0, lengths[0], lengths[0] + lengths[1]]
    offsets = {
        "ragged_offset_q": _ints([0, _S_KV, 2 * _S_KV]),
        "ragged_offset_k": _ints(starts),
    }
    tensors = {
        n: strided_array(packed((getattr(req, n).volume,), "fp16"))
        for n in ("q", "k", "v", "o")
    }
    plan = _LaunchPlan(req, {**tensors, **offsets})
    assert plan.k_inplace is plan.v_inplace is inplace
    if inplace:
        assert plan.k_cache.data_ptr() == tensors["k"].data_ptr()


def test_the_table_binds_k_and_v_both_in_place_and_copied():
    """``test_binding_moves_data_faithfully`` runs both K/V paths."""
    seen = set()
    for case in _CASES:
        req = request_from_case(case, ARCH)
        tensors = bind_tensors(case, H.to_device_arrays(H.materialize(case)), req)
        seen.add(_LaunchPlan(req, tensors).k_inplace)
        if seen == {True, False}:
            return
    pytest.fail(f"the case table binds K only with k_inplace in {seen}")


# --- dropout: what reaches the kernel ------------------------------------------


def _bind_dropout(monkeypatch, current, req, tensors):
    """``sdpa_unified_bind`` with the current stream faked as ``current`` and
    the kernel replaced by a recorder of its keyword arguments."""
    from dispatch.attention import bindings
    from dispatch.sdpa import bind_shared
    from kernels.common import attention_unified

    monkeypatch.setattr(
        bindings, "validate_tuning_attention_tensors", lambda problem, t, **kw: 1
    )
    monkeypatch.setattr(bind_shared, "resolve_stream", lambda s, device=None: current)
    calls = []
    monkeypatch.setattr(
        attention_unified, "run_unified_attention_torch", lambda **kw: calls.append(kw)
    )
    return sdpa_unified_bind(req, tensors), calls


def _dropout_request(**dropout):
    lens = packed((2, 1, 1, 1), "int32")
    return make_request(
        d=64,
        s_q=8,
        s_kv=12,
        right_bound=0,
        diagonal="bottom_right",
        padding_mask=True,
        seq_len_q=lens,
        seq_len_kv=lens,
        dropout=seeded_dropout(0.3, **dropout),
    )


def _dropout_tensors(req, **rng):
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["seq_len_q"] = _ints([5, 8])
    tensors["seq_len_kv"] = _ints([12, 3])
    return tensors | rng


def test_by_value_dropout_reaches_the_kernel_with_the_declared_extents(
    monkeypatch, current_stream
):
    """The mask spans the declared s_q x s_kv, not the longest sequence, and
    seed and offset are read again at every launch."""
    req = _dropout_request(by_value=True, offset="int32")
    tensors = _dropout_tensors(req, dropout_seed=2**40, dropout_offset=7)
    binding, calls = _bind_dropout(monkeypatch, current_stream, req, tensors)
    binding.launch()
    tensors["dropout_offset"] = 8
    binding.launch()
    assert [c["dropout_offset"] for c in calls] == [7, 8]
    call = calls[0]
    assert (call["dropout_seed"], call["dropout_p"]) == (2**40, 0.3)
    problem = call["problem"]
    assert problem.dropout
    assert (problem.max_seqlen_q, problem.max_seqlen_k) == (8, 12)


def test_device_dropout_seed_and_offset_reach_the_kernel_as_arrays(
    monkeypatch, current_stream
):
    req = _dropout_request()
    seed = _ints([3], np.int64)
    offset = _ints([4], np.int64)
    tensors = _dropout_tensors(req, dropout_seed=seed, dropout_offset=offset)
    binding, calls = _bind_dropout(monkeypatch, current_stream, req, tensors)
    binding.launch()
    assert calls[0]["dropout_seed"] is seed and calls[0]["dropout_offset"] is offset


class _HostInts:
    """Host-memory lengths, as hipDNN may pass them: the binder reads them on
    the host, so they need not share the dump's device."""

    def __init__(self, values):
        self._values = np.asarray(values, np.int32)

    def info(self):
        return replace(_ints(self._values).info(), device=None)

    def values(self):
        return self._values


def test_rng_dump_is_served_with_host_lengths(monkeypatch, current_stream):
    from kernels.common import attention_dropout_dump

    dumps = []
    monkeypatch.setattr(
        attention_dropout_dump,
        "_dropout_dump_launcher",
        lambda arch: lambda vals, config: dumps.append(vals),
    )
    req = _dropout_request(by_value=True)
    req = replace(req, dropout=replace(req.dropout, rng_dump=packed((2, 4, 8, 12))))
    rng_dump = DeviceArray(np.zeros((2, 4, 8, 12), np.float32))
    tensors = _dropout_tensors(req, dropout_seed=1, dropout_offset=2, rng_dump=rng_dump)
    tensors["seq_len_q"] = _HostInts([5, 8])
    tensors["seq_len_kv"] = _HostInts([12, 3])
    binding, _ = _bind_dropout(monkeypatch, current_stream, req, tensors)
    binding.launch()
    assert [d["rng_dump"] for d in dumps] == [rng_dump]


@pytest.mark.parametrize(
    "name", ["q", "k", "v", "o", "stats", "dropout_seed", "dropout_offset"]
)
def test_rng_dump_overlapping_a_callers_array_is_refused_at_bind(
    monkeypatch, current_stream, name
):
    req = replace(_dropout_request(), stats=packed((2, 4, 8, 1), "fp32"))
    req = replace(req, dropout=replace(req.dropout, rng_dump=packed((2, 4, 8, 12))))
    tensors = _dropout_tensors(
        req,
        stats=DeviceArray(np.zeros((2, 4, 8, 1), np.float32)),
        dropout_seed=DeviceArray(np.array([5], np.int64)),
        dropout_offset=DeviceArray(np.array([6], np.int64)),
    )
    tensors["rng_dump"] = AliasArray(tensors[name], (2, 4, 8, 12))
    with pytest.raises(ValueError, match=f"rng_dump overlaps {name}"):
        _bind_dropout(monkeypatch, current_stream, req, tensors)


def test_dropout_without_its_seed_is_refused_at_bind(monkeypatch, current_stream):
    req = _dropout_request(by_value=True)
    with pytest.raises(ValueError, match=r"dropout_seed: the request has dropout"):
        _bind_dropout(
            monkeypatch, current_stream, req, _dropout_tensors(req, dropout_offset=1)
        )


def test_no_dropout_launch_passes_no_dropout_arguments(monkeypatch, current_stream):
    """Seed and offset given for a request without dropout are not read."""
    req = replace(_dropout_request(), dropout=None)
    tensors = _dropout_tensors(req, dropout_seed=1, dropout_offset=2)
    binding, calls = _bind_dropout(monkeypatch, current_stream, req, tensors)
    binding.launch()
    assert not {"dropout_seed", "dropout_offset", "dropout_p"} & set(calls[0])
    assert not calls[0]["problem"].dropout


def test_explicit_mask_and_scale_reach_the_kernel_at_every_launch(
    monkeypatch, current_stream
):
    """The mask and scale are read per launch like seed and offset; no
    probability reaches the kernel, and the problem keeps the declared extents
    the mask is indexed over."""
    req = replace(_dropout_request(), dropout=explicit_dropout((1, 4, 8, 12)))
    mask = DeviceArray(np.ones((1, 4, 8, 12), np.float32))
    tensors = _dropout_tensors(req, dropout_mask=mask, dropout_scale=1.5)
    binding, calls = _bind_dropout(monkeypatch, current_stream, req, tensors)
    binding.launch()
    tensors["dropout_scale"] = 2.0
    binding.launch()
    assert [c["dropout_scale"] for c in calls] == [1.5, 2.0]
    call = calls[0]
    assert call["dropout_mask"] is mask
    assert not {"dropout_seed", "dropout_offset", "dropout_p"} & set(call)
    problem = call["problem"]
    assert problem.dropout_mask and not problem.dropout
    assert (problem.max_seqlen_q, problem.max_seqlen_k) == (8, 12)


# --- additive bias: in-place choice and refusals ---------------------------------


def _bias_array(dims, dtype: str) -> DeviceArray:
    """A device bias of ``dims`` holding random values, stored as ``dtype``."""
    values = np.random.default_rng(len(dims)).standard_normal(dims)
    return DeviceArray(encode(values, dtype), dtype)


def _bias_plan(bias_dtype="fp32", dims=(2, 4, 8, 8), bias_array=None):
    from dispatch.sdpa import SdpaBias

    req = make_request(d=64, bias=SdpaBias(packed(dims, bias_dtype)))
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    tensors["bias"] = (
        _bias_array(dims, bias_dtype) if bias_array is None else bias_array
    )
    return _LaunchPlan(req, tensors), tensors["bias"]


def test_an_f32_bias_is_used_in_place():
    plan, bias = _bias_plan("fp32")
    assert plan.bias.ws is None
    args = plan.bias.kernel_args()
    assert args["additive_bias"].data_ptr() == bias.data_ptr()
    assert args["additive_bias_sq_stride"] == 8


class _BiasInOutputMemory:
    """An f32 bias described at the address of the output O: a bias view cut out
    of O's storage. Only its description is read; nothing writes through it."""

    def __init__(self, bias: DeviceArray, data_ptr: int) -> None:
        self._info = replace(array_info(bias), data_ptr=data_ptr)

    def info(self):
        return self._info

    def values(self):
        raise AssertionError("the bias is read on the device only")


def test_an_f32_bias_that_shares_the_outputs_memory_is_converted_not_read_in_place():
    """The kernel writes O in place while other workgroups still read the bias, so
    a bias whose bytes meet O's goes through the f32 workspace, a copy made before
    the launch, instead of being read in place."""
    from dispatch.sdpa import SdpaBias

    dims = (2, 4, 8, 8)
    req = make_request(d=64, bias=SdpaBias(packed(dims, "fp32")))
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    out_start = array_info(tensors["o"]).data_ptr
    tensors["bias"] = _BiasInOutputMemory(_bias_array(dims, "fp32"), out_start)
    plan = _LaunchPlan(req, tensors)
    assert plan.o_inplace
    assert plan.bias.ws is not None
    assert plan.bias.kernel_args()["additive_bias"] is plan.bias.ws


@pytest.mark.parametrize("dtype", ["fp16", "bf16"])
def test_a_half_precision_bias_is_converted_into_an_f32_workspace(dtype):
    plan, bias = _bias_plan(dtype)
    assert plan.bias.ws is not None and array_info(plan.bias.ws).dtype == "fp32"
    plan.pack()
    np.testing.assert_array_equal(host_float64(plan.bias.ws), host_float64(bias))


def test_a_bias_key_dim_of_one_is_expanded_into_the_workspace():
    plan, bias = _bias_plan("fp32", dims=(1, 1, 8, 1))
    assert array_info(plan.bias.ws).shape == (1, 1, 8, 8)
    plan.pack()
    np.testing.assert_array_equal(
        host_float64(plan.bias.ws),
        np.broadcast_to(host_float64(bias), (1, 1, 8, 8)),
    )


def test_a_bias_that_is_not_key_contiguous_is_copied_not_refused():
    wide = _bias_array((2, 4, 8, 16), "fp32").view((2, 4, 8, 8), (512, 128, 16, 2))
    plan, _ = _bias_plan("fp32", bias_array=wide)
    assert plan.bias.ws is not None
    plan.pack()
    np.testing.assert_array_equal(host_float64(plan.bias.ws), host_float64(wide))


def test_a_request_with_a_bias_needs_the_bias_tensor():
    from dispatch.sdpa import SdpaBias

    req = make_request(d=64, bias=SdpaBias(packed((2, 4, 8, 8), "fp32")))
    tensors = {n: strided_array(getattr(req, n)) for n in ("q", "k", "v", "o")}
    with pytest.raises(ValueError, match="no 'bias'"):
        _LaunchPlan(req, tensors)


def test_a_bias_of_the_wrong_dtype_or_shape_is_refused():
    with pytest.raises(ValueError, match="must be"):
        _bias_plan("fp32", bias_array=_bias_array((2, 4, 8, 8), "fp16"))
    with pytest.raises(ValueError, match="not the request's dims"):
        _bias_plan("fp32", bias_array=_bias_array((2, 4, 8, 9), "fp32"))
