# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The SDPA request case table: one named ``SdpaRequest`` per case.

This is the dispatch-contract table, keyed by request; the kernel coverage
table keyed by ``SdpaCase`` is ``cases.py``. Small shapes on purpose: the table
is for dispatch verdicts and for checking kernels against
``sdpa_reference_from_request``, and every case has to run on the CPU
reference in milliseconds. Together the cases report every feature in
``SDPA_FEATURES`` at least once, including the ones every candidate declines,
so a candidate's verdict on each one is recorded rather than assumed.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from dispatch.sdpa import (
    SdpaBias,
    SdpaDropout,
    SdpaFp8,
    SdpaPaged,
    SdpaRequest,
    SdpaTensor,
)

__all__ = [
    "CASES",
    "bhsd",
    "bshd",
    "make_request",
    "make_tensors",
    "packed",
    "ragged_offset",
]

ARCH = "gfx950"


def packed(dims: tuple[int, ...], dtype: str = "fp32") -> SdpaTensor:
    """A row-major (fully packed) tensor."""
    strides, acc = [], 1
    for d in reversed(dims):
        strides.append(acc)
        acc *= d
    return SdpaTensor(dtype, tuple(dims), tuple(reversed(strides)))


def bhsd(b: int, h: int, s: int, d: int, dtype: str = "fp16") -> SdpaTensor:
    return packed((b, h, s, d), dtype)


def bshd(b: int, h: int, s: int, d: int, dtype: str = "fp16") -> SdpaTensor:
    return SdpaTensor(dtype, (b, h, s, d), (s * h * d, d, h * d, 1))


def make_request(
    b: int = 2,
    h_q: int = 4,
    h_k: int = 4,
    s_q: int = 8,
    s_kv: int = 8,
    d: int = 16,
    d_v: int | None = None,
    h_v: int | None = None,
    dtype: str = "fp16",
    layout=bshd,
    **overrides,
) -> SdpaRequest:
    """A contiguous BSHD request with a baked scale; ``overrides`` replace fields."""
    d_v = d if d_v is None else d_v
    h_v = h_k if h_v is None else h_v
    base = SdpaRequest(
        arch=ARCH,
        q=layout(b, h_q, s_q, d, dtype),
        k=layout(b, h_k, s_kv, d, dtype),
        v=layout(b, h_v, s_kv, d_v, dtype),
        o=layout(b, h_q, s_q, d_v, dtype),
        scale_source="value",
        scale=d**-0.5,
    )
    return replace(base, **overrides) if overrides else base


def paged(req: SdpaRequest, block_size: int = 4) -> SdpaRequest:
    """``req`` with K/V moved into a paged cache: ``[num_blocks, H, block_size,
    D]`` containers, each batch's keys addressed through its own page-table
    entries."""
    b, h_k, s_kv, d = req.k.dims
    pages = -(-s_kv // block_size)
    seq_lens = packed((b, 1, 1, 1), "int32")
    table = packed((b, 1, pages, 1), "int32")
    return replace(
        req,
        k=bshd(b * pages, h_k, block_size, d, req.k.dtype),
        v=bshd(b * pages, req.v.dims[1], block_size, req.v.dims[3], req.v.dtype),
        seq_len_q=seq_lens,
        seq_len_kv=seq_lens,
        paged=SdpaPaged(table, table, s_kv),
    )


def _scalar(dtype: str = "fp32") -> SdpaTensor:
    return packed((1,), dtype)


def seeded_dropout(
    p: float | None = 0.1,
    *,
    by_value: bool = False,
    seed: str = "int64",
    offset: str = "int64",
) -> SdpaDropout:
    """Dropout in the form the kernels take: probability, seed and offset."""
    return SdpaDropout(
        p,
        seed=replace(_scalar(seed), by_value=by_value),
        offset=replace(_scalar(offset), by_value=by_value),
    )


def explicit_dropout(
    dims: tuple[int, ...] = (2, 4, 8, 8), *, by_value: bool = True
) -> SdpaDropout:
    """hipDNN's explicit form: a FLOAT mask of ``dims`` (``[B|1, H_q|1, Sq,
    Skv]``) and a one-element FLOAT scale, by value or in device memory."""
    return SdpaDropout(
        None, mask=packed(dims), scale=replace(_scalar(), by_value=by_value)
    )


# Batch and head extents of the explicit mask (1 broadcasts that dim) paired
# with the scale form: the two are independent launch inputs, so each form
# meets a different shape instead of the full cross.
MASK_BH_FORMS = {
    "full-device": ((2, 4), False),
    "both_broadcast-by_value": ((1, 1), True),
    "batch_broadcast-device": ((1, 4), False),
    "head_broadcast-by_value": ((2, 1), True),
}


def dropout_mask_refusals(req) -> dict:
    """Explicit-mask dropout groups the SDPA gates decline for ``req``, with
    the feature their reason starts with and a fragment of it;
    ``explicit_dropout`` at ``req``'s ``[B, H_q, Sq, Skv]`` is served."""
    dims = (req.batch, req.h_q, req.s_q, req.s_kv)
    b, h, s_q, s_kv = dims
    served = explicit_dropout(dims)
    seeded = seeded_dropout()
    return {
        "scale_without_mask": (
            replace(seeded, scale=_scalar()),
            "dropout_scale",
            "only with a dropout mask",
        ),
        "with_probability": (
            replace(served, probability=0.1),
            "dropout_mask",
            "two dropout forms",
        ),
        "with_seed_and_offset": (
            replace(served, seed=seeded.seed, offset=seeded.offset),
            "dropout_mask",
            "two dropout forms",
        ),
        "with_rng_dump": (
            replace(served, rng_dump=packed(dims)),
            "dropout_mask",
            "no rng_dump to write",
        ),
        "uint8": (
            replace(served, mask=packed(dims, "uint8")),
            "dropout_mask",
            "read a fp32 mask, got uint8",
        ),
        "short_keys": (
            replace(served, mask=packed((b, h, s_q, s_kv - 1))),
            "dropout_mask",
            "dims [B|1, H_q|1, Sq, Skv]",
        ),
        "kv_heads": (
            replace(served, mask=packed((b, h + 1, s_q, s_kv))),
            "dropout_mask",
            "dims [B|1, H_q|1, Sq, Skv]",
        ),
        "rank_two": (
            replace(served, mask=packed((s_q, s_kv))),
            "dropout_mask",
            "dims [B|1, H_q|1, Sq, Skv]",
        ),
        "key_stride": (
            replace(
                served,
                mask=SdpaTensor("fp32", dims, (h * s_q * s_kv, s_q * s_kv, 1, s_q)),
            ),
            "dropout_mask",
            "key stride 1",
        ),
        "unaligned": (
            replace(served, mask=replace(packed(dims), alignment=2)),
            "dropout_mask",
            "4-byte aligned",
        ),
        "scale_missing": (
            replace(served, scale=None),
            "dropout_scale",
            "it is missing",
        ),
        "scale_fp16": (
            replace(served, scale=replace(_scalar("fp16"), by_value=True)),
            "dropout_scale",
            "one fp32 element",
        ),
        "scale_two_elements": (
            replace(served, scale=packed((2,))),
            "dropout_scale",
            "one fp32 element",
        ),
        "scale_unaligned": (
            replace(served, scale=replace(_scalar(), alignment=2)),
            "dropout_scale",
            "4-byte aligned",
        ),
    }


# Dropout groups in the served form's shape that the SDPA gates decline on a
# value, with a fragment of the "dropout: ..." reason.
DROPOUT_VALUE_REFUSALS = {
    "probability_one": (seeded_dropout(1.0), "probability in [0, 1)"),
    "probability_negative": (seeded_dropout(-0.1), "probability in [0, 1)"),
    "probability_nan": (seeded_dropout(float("nan")), "probability in [0, 1)"),
    "probability_unset": (seeded_dropout(None), "without a dropout probability"),
    "seed_missing": (
        SdpaDropout(0.1, offset=_scalar("int64")),
        "the seed is missing",
    ),
    "offset_missing": (
        SdpaDropout(0.1, seed=_scalar("int64")),
        "the offset is missing",
    ),
    "seed_float": (
        SdpaDropout(0.1, seed=_scalar(), offset=_scalar("int64")),
        "seed must be one INT64 or INT32 element",
    ),
    "offset_two_elements": (
        SdpaDropout(0.1, seed=_scalar("int64"), offset=packed((2,), "int64")),
        "offset must be one INT64 or INT32 element",
    ),
    "seed_device_misaligned": (
        SdpaDropout(
            0.1,
            seed=replace(_scalar("int64"), alignment=4),
            offset=_scalar("int64"),
        ),
        "the device seed is 4-byte aligned",
    ),
    "seed_device_int32": (
        seeded_dropout(seed="int32"),
        "a device INT32 seed is not supported",
    ),
}


def dropout_dump_refusals(req) -> dict:
    """Seeded dropout groups with an rng_dump the SDPA gates decline for
    ``req``, with a fragment of the "dropout: ..." reason; ``rng_dump`` of
    ``seeded_dropout`` at ``req``'s ``[B, H_q, Sq, Skv]`` is served."""
    dims = (req.batch, req.h_q, req.s_q, req.s_kv)
    b, h, s_q, s_kv = dims
    padded_rows = SdpaTensor(
        "fp32", dims, (h * s_q * (s_kv + 1), s_q * (s_kv + 1), s_kv + 1, 1)
    )
    return {
        "probability_zero": (
            replace(seeded_dropout(0.0), rng_dump=packed(dims)),
            "dumps no mask at probability 0",
        ),
        "fp16": (
            replace(seeded_dropout(), rng_dump=packed(dims, "fp16")),
            "rng_dump must be FLOAT",
        ),
        "short_keys": (
            replace(seeded_dropout(), rng_dump=packed((b, h, s_q, s_kv - 1))),
            "rng_dump must be FLOAT",
        ),
        "padded_rows": (
            replace(seeded_dropout(), rng_dump=padded_rows),
            "writes a contiguous rng_dump",
        ),
        "unaligned": (
            replace(seeded_dropout(), rng_dump=replace(packed(dims), alignment=2)),
            "4-byte aligned",
        ),
    }


def _lse(b: int = 2, h: int = 4, s: int = 8) -> SdpaTensor:
    return packed((b, h, s, 1), "fp32")


def ragged_offset(batch: int, dtype: str = "int32") -> SdpaTensor:
    """The ``(B + 1, 1, 1, 1)`` offset tensor hipDNN pairs with a ragged operand."""
    return packed((batch + 1, 1, 1, 1), dtype)


def _ragged(t: SdpaTensor) -> SdpaTensor:
    return replace(
        t, ragged_offset=ragged_offset(t.dims[0]), ragged_offset_multiplier=t.strides[2]
    )


def _batch_padded(t: SdpaTensor, extra: int) -> SdpaTensor:
    """Same layout, with ``extra`` elements of padding between batches."""
    return replace(t, strides=(t.strides[0] + extra,) + t.strides[1:])


def _cases() -> dict[str, SdpaRequest]:
    base = make_request()
    seq_lens = packed((2, 1, 1, 1), "int32")
    cases = {
        "dense_bshd": base,
        "dense_bhsd": make_request(layout=bhsd),
        "bf16": make_request(dtype="bf16"),
        "gqa": make_request(h_q=8, h_k=2),
        "mqa": make_request(h_q=8, h_k=1),
        "kv_heads_differ": make_request(h_q=8, h_k=2, h_v=4),
        "d_v_differs": make_request(d=16, d_v=8),
        "dtype_mixed": replace(base, o=bshd(2, 4, 8, 16, "fp32")),
        "compute_fp16": replace(base, compute_dtype="fp16"),
        "strided": replace(
            base, q=SdpaTensor("fp16", (2, 4, 8, 16), (1024, 16, 128, 1))
        ),
        "kv_layout_differs": replace(base, k=bhsd(2, 4, 8, 16)),
        "o_layout_differs": replace(base, o=bhsd(2, 4, 8, 16)),
        "batch_stride": replace(base, q=_batch_padded(base.q, 64)),
        "d_stride": replace(
            base, v=SdpaTensor("fp16", (2, 4, 8, 16), (1024, 32, 128, 2))
        ),
        "unaligned": replace(base, q=replace(base.q, alignment=4)),
        "scale_default": replace(base, scale_source="default"),
        "scale_tensor": replace(base, scale_source="tensor", scale_tensor=_scalar()),
        "causal_tl": replace(base, right_bound=0),
        "causal_br_square": replace(base, right_bound=0, diagonal="bottom_right"),
        "causal_br": make_request(
            s_q=4, s_kv=8, right_bound=0, diagonal="bottom_right"
        ),
        "window_causal": replace(base, left_bound=3, right_bound=0),
        "window_br": make_request(
            s_q=4, s_kv=8, left_bound=3, right_bound=0, diagonal="bottom_right"
        ),
        "noncausal_window": replace(base, left_bound=2, right_bound=1),
        "window_left_only": replace(base, left_bound=2),
        "bias_full": replace(base, bias=SdpaBias(packed((2, 4, 8, 8)))),
        "bias_broadcast": replace(base, bias=SdpaBias(packed((8, 8)))),
        "alibi": replace(base, alibi=True),
        "padded": replace(base, seq_len_q=seq_lens, seq_len_kv=seq_lens),
        "padding_mask_only": replace(base, padding_mask=True),
        "ragged": replace(
            base,
            q=_ragged(base.q),
            k=_ragged(base.k),
            v=_ragged(base.v),
            o=_ragged(base.o),
        ),
        # The served form: probability plus device int64 seed and offset.
        "dropout": replace(
            base,
            dropout=SdpaDropout(0.1, seed=_scalar("int64"), offset=_scalar("int64")),
        ),
        "dropout_by_value": replace(
            base,
            dropout=SdpaDropout(
                0.25,
                seed=replace(_scalar("int64"), by_value=True),
                offset=replace(_scalar("int32"), by_value=True),
            ),
        ),
        "dropout_ragged": replace(
            base,
            q=_ragged(base.q),
            k=_ragged(base.k),
            v=_ragged(base.v),
            o=_ragged(base.o),
            dropout=SdpaDropout(0.5, seed=_scalar("int64"), offset=_scalar("int64")),
        ),
        # hipDNN's explicit form: a FLOAT mask and its scale, by value with a
        # full mask, from device memory with a broadcast one.
        "dropout_mask": replace(base, dropout=explicit_dropout()),
        "dropout_scale": replace(
            base, dropout=explicit_dropout((1, 4, 8, 8), by_value=False)
        ),
        # The Philox mask written out for the caller.
        "rng_dump": replace(
            base,
            dropout=SdpaDropout(
                0.1,
                seed=_scalar("int64"),
                offset=_scalar("int64"),
                rng_dump=packed((2, 4, 8, 8)),
            ),
        ),
        # K/V are [num_blocks, H, block_size, D] containers: 6 blocks of 4 keys,
        # each batch's 8 keys addressed through 2 page-table entries.
        "paged": replace(
            base,
            k=bshd(6, 4, 4, 16),
            v=bshd(6, 4, 4, 16),
            seq_len_q=seq_lens,
            seq_len_kv=seq_lens,
            paged=SdpaPaged(
                packed((2, 1, 2, 1), "int32"), packed((2, 1, 2, 1), "int32"), 8
            ),
        ),
        "block_mask": replace(base, block_mask=packed((2, 4, 1, 1), "uint8")),
        "sinks": replace(base, sink_token=packed((1, 4, 1, 1), "fp32")),
        "fp8": make_request(
            dtype="fp8_e4m3",
            o=bshd(2, 4, 8, 16, "bf16"),
            fp8=SdpaFp8(descale_q=_scalar(), descale_k=_scalar(), descale_v=_scalar()),
        ),
        "fp8_s_o": make_request(
            dtype="fp8_e4m3",
            fp8=SdpaFp8(
                descale_q=_scalar(),
                descale_k=_scalar(),
                descale_v=_scalar(),
                descale_s=_scalar(),
                scale_s=_scalar(),
                scale_o=_scalar(),
                amax_s=_scalar(),
                amax_o=_scalar(),
            ),
        ),
        "lse": replace(base, stats=_lse()),
        "causal_br_lse": make_request(
            s_q=4,
            s_kv=8,
            right_bound=0,
            diagonal="bottom_right",
            stats=_lse(s=4),
        ),
        "max_sum_exp": replace(base, max=_lse(), sum_exp=_lse()),
        "mma_core_mode": replace(base, mma_core_mode="fp32"),
        "implementation_unified": replace(base, implementation="unified"),
        "implementation_composite": replace(base, implementation="composite"),
    }
    return cases


CASES: dict[str, SdpaRequest] = _cases()


def _pack_ragged(x: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Logical ``(B, H, S_max, D)`` -> flat packed BSHD holding each batch's first rows."""
    return np.concatenate(
        [x[b, :, :n].transpose(1, 0, 2).reshape(-1) for b, n in enumerate(lengths)]
    )


def make_tensors(req: SdpaRequest, seed: int = 0) -> dict[str, np.ndarray]:
    """Random inputs for ``sdpa_reference(req, ...)``, keyed as it expects.

    Dense operands are logical float32 arrays. Ragged Q/K/V are packed buffers
    with token-unit offsets (``ragged_offset_multiplier`` is the sequence
    stride, as in hipDNN's golden bundles); K and V share K's offsets.
    """
    rng = np.random.default_rng(seed)
    b = req.batch
    tensors: dict[str, np.ndarray] = {}
    lengths = {
        "q": rng.integers(1, req.s_q + 1, b),
        "k": rng.integers(1, req.s_kv + 1, b),
    }
    for name in ("q", "k", "v"):
        t = getattr(req, name)
        x = rng.standard_normal(t.dims).astype(np.float32)
        if not t.ragged:
            tensors[name] = x
            continue
        n = lengths["q" if name == "q" else "k"]
        tensors[name] = _pack_ragged(x, n)
        tensors[f"ragged_offset_{name}"] = np.concatenate([[0], np.cumsum(n)])
    if req.seq_len_q is not None:
        tensors["seq_len_q"] = lengths["q"]
    if req.seq_len_kv is not None:
        tensors["seq_len_kv"] = lengths["k"]
    if req.scale_tensor is not None:
        tensors["scale"] = np.full(req.scale_tensor.dims, 0.25, np.float32)
    if req.bias is not None:
        tensors["bias"] = rng.standard_normal(req.bias.tensor.dims).astype(np.float32)
    if req.dropout is not None and req.dropout.mask is not None:
        # Mostly 0/1 with some other weights: the mask multiplies P, whatever
        # its values.
        mask = (rng.random(req.dropout.mask.dims) < 0.7).astype(np.float32)
        mask[rng.random(mask.shape) < 0.1] = 0.5
        tensors["dropout_mask"] = mask
        scale = 1.25
        by_value = req.dropout.scale is not None and req.dropout.scale.by_value
        tensors["dropout_scale"] = scale if by_value else np.full(1, scale, np.float32)
    elif req.dropout is not None:
        # Host ints: the reference reads them; a binder wants the request's
        # form (an int by value, else a device array).
        for name in ("dropout_seed", "dropout_offset"):
            tensors[name] = int(rng.integers(0, 2**31))
    if req.fp8 is not None:
        for name in ("descale_q", "descale_k", "descale_v"):
            t = getattr(req.fp8, name)
            if t is not None:
                tensors[name] = rng.uniform(0.5, 1.5, t.dims).astype(np.float32)
    return tensors
