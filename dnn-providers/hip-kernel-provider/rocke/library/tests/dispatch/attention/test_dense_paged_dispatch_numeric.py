# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""Paged K/V requests served end to end through dispatch on gfx942 and gfx950
(GPU). The host-only dispatcher contract of the same requests is in
``test_dense_paged_dispatch.py``."""

import math

import pytest
from dispatch.attention import dispatch_attention
from rocke.tests.gpu import current_device_arch_in

from ..._dense_paged_stand_ins import pinned
from ..._dense_paged_varlen_inputs import (
    check_sequences,
    guarded_packed_output,
    paged_varlen_inputs,
)
from .test_dense_paged_dispatch import _BS, _CASES, _D, _HKV, _HQ, _SQ, _request


def _check_paged_varlen_dispatch_on_gpu(
    arch, spec_id, lens, *, one_seq_4d=False, q_lens=None, request_seqlen=None
):
    """Sequences of ``lens`` served end to end through dispatch: packed Q, pages
    permuted in a 2x cache whose unused pages and past-length slots are NaN, a
    table padded with garbage ids and a NaN-filled output, against per-sequence
    float64 references (sliding window unless bottom-right). ``one_seq_4d``: one
    sequence passed as [1, S, Hq, D] without cu_seqlens_q, which the binding
    then builds.
    ``q_lens``: shorter query lengths, requested as bottom-right causal (no
    window); the reference shifts each sequence by its kv_len - q_len.
    ``request_seqlen`` (top-left): the request's maxima, when above every
    sequence's lengths."""
    current_device_arch_in((arch,), subject=f"the {arch} paged dispatch")
    bottom_right = q_lens is not None
    assert not (bottom_right and request_seqlen), "request_seqlen is top-left only"
    window = 0 if bottom_right else 1024
    seqlen = max(lens) if request_seqlen is None else request_seqlen
    inputs = paged_varlen_inputs(
        lens,
        _BS,
        _D,
        "fp16",
        hq=_HQ,
        hkv=_HKV,
        q_lens=q_lens,
        table_width=-(-seqlen // _BS),  # the request's maxima size the table
    )
    out = guarded_packed_output(inputs, "fp16")
    total = inputs.q.shape[0]
    tensors = {
        "q": inputs.q,
        "k": inputs.k_cache,
        "v": inputs.v_cache,
        "out": out,
        **inputs.paged_args(),
    }
    if one_seq_4d:
        tensors["q"] = inputs.q.view((1, total, _HQ, _D))
        tensors["out"] = out.view((1, total, _HQ, _D))
        del tensors["cu_seqlens_q"]
    req = _request(
        arch,
        batch=len(lens),
        seqlen_q=(
            int(max(inputs.cu_seqlens_q[1:] - inputs.cu_seqlens_q[:-1]))
            if request_seqlen is None
            else request_seqlen
        ),
        seqlen_k=seqlen,
        sliding_window=window,
        mask_type=2 if bottom_right else 1,
    )
    result = dispatch_attention(pinned(req, spec_id))
    assert result.spec.kernel_spec.varlen
    assert result.spec.kernel_spec.causal_bottom_right == bottom_right
    result.bind_torch(tensors).launch()

    ref, _ = inputs.reference(
        1.0 / math.sqrt(_D), window=window, bottom_right=bottom_right
    )
    check_sequences(inputs, out, ref, "fp16", f"{arch} {spec_id}")


@pytest.mark.gpu
@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_one_sequence_bottom_right_dispatch_matches_the_reference_on_gpu(arch, spec_id):
    _check_paged_varlen_dispatch_on_gpu(
        arch, spec_id, [_SQ], q_lens=[512], one_seq_4d=True
    )


@pytest.mark.gpu
@pytest.mark.parametrize("arch,spec_id", _CASES)
@pytest.mark.parametrize(
    "seqlen", [1000, 1088], ids=["partial_kv_tile", "partial_q_tile"]
)
def test_one_sequence_partial_tile_dispatch_matches_the_reference_on_gpu(
    arch, spec_id, seqlen
):
    _check_paged_varlen_dispatch_on_gpu(arch, spec_id, [seqlen], one_seq_4d=True)


@pytest.mark.gpu
@pytest.mark.parametrize("arch,spec_id", _CASES)
def test_one_sequence_shorter_than_the_request_matches_the_reference_on_gpu(
    arch, spec_id
):
    # seqused_k[0] one KV tile below max_seqlen_k: a body that ran every
    # compile-time KV tile would fold the NaN slots past kv_len into the softmax.
    block_n = dispatch_attention(
        pinned(_request(arch), spec_id)
    ).spec.kernel_spec.block_n
    _check_paged_varlen_dispatch_on_gpu(
        arch, spec_id, [_SQ - block_n], request_seqlen=_SQ
    )
