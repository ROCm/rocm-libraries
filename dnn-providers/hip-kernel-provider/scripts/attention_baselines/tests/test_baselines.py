# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT

"""The baselines' ``supports`` decisions and loading, without torch or a GPU.

``run`` needs torch, AITER / FlyDSL and a device; the GPU runs of the harness
exercise it.
"""

from __future__ import annotations

import pytest

from attention_baselines import _inputs as I
from attention_baselines import aiter_ua, flydsl, flydsl_gfx1250, torch_sdpa
from benchmarks.common.attention_baselines import Baseline, load_baselines
from dispatch.attention_spec.spec import load_spec

_BASE = {
    "schema_version": 1, "dtype": "bf16", "batch": 2, "heads": {"q": 8, "kv": 2},
    "seq_len": {"q": 128, "kv": 128}, "head_dim": 128, "fwd": {},
}  # fmt: skip


def _spec(**body):
    base = dict(_BASE)
    if "varlen" in body:  # a varlen spec names its lengths instead
        del base["batch"], base["seq_len"]
    return load_spec({**base, **body})


_CAUSAL = {"type": "causal"}
_TOP_LEFT = {"type": "causal", "align": "top_left"}
_DECODE = {"seq_len": {"q": 1, "kv": 4096}, "mask": _CAUSAL}


def test_every_export_is_a_baseline_with_a_unique_name():
    loaded = load_baselines([
        "attention_baselines.aiter_ua:UA", "attention_baselines.aiter_ua:UA_2D",
        "attention_baselines.torch_sdpa:FLASH", "attention_baselines.flydsl:FLYDSL",
        "attention_baselines.flydsl_gfx1250:FLYDSL",
    ])  # fmt: skip
    assert all(isinstance(b, Baseline) for b in loaded)
    assert len({b.name for b in loaded}) == 5


def test_problem_reads_the_spec():
    p = I.problem(_spec(mask={"type": "sliding_window", "left": 8}, softcap=30.0))
    assert (p.left, p.right, p.mask, p.softcap, p.square) == (
        7,
        0,
        "sliding_window",
        True,
        True,
    )
    assert not p.causal and p.bottom_right
    p = I.problem(
        _spec(varlen={"seq_lens_q": [3, 5], "seq_lens_kv": [7, 9]}, mask=_TOP_LEFT)
    )
    assert p.varlen and p.lens_q == (3, 5) and p.top_left and not p.bottom_right
    assert I.problem(_spec(**_DECODE)).decode


@pytest.mark.parametrize(
    "body, ok",
    [
        ({"mask": _CAUSAL}, True),
        (_DECODE, True),
        ({"mask": {"type": "sliding_window", "left": 64}}, True),
        ({"mask": "none"}, False),  # AITER is causal
        ({"seq_len": {"q": 64, "kv": 128}, "mask": _TOP_LEFT}, False),
        ({"mask": _CAUSAL, "head_dim": {"qk": 192, "v": 128}}, False),
        ({"mask": _CAUSAL, "bias": {"broadcast": "full"}}, False),
        ({"mask": _CAUSAL, "sinks": True, "softcap": 20.0, "alibi": True}, True),
    ],
)
def test_aiter_ua_supports(body, ok):
    for baseline in (aiter_ua.UA, aiter_ua.UA_2D):
        assert baseline.supports(_spec(**body), "fwd", "gfx950")[0] is ok, body
    assert not aiter_ua.UA.supports(_spec(mask=_CAUSAL, bwd={}), "bwd", "gfx950")[0]


@pytest.mark.parametrize(
    "body, ok",
    [
        ({"mask": "none"}, True),
        ({"mask": _CAUSAL}, True),  # square: the alignments coincide
        ({"seq_len": {"q": 64, "kv": 128}, "mask": _TOP_LEFT}, True),
        ({"seq_len": {"q": 64, "kv": 128}, "mask": _CAUSAL}, False),
        (_DECODE, True),  # one query: bottom-right causal masks nothing
        ({"mask": {"type": "sliding_window", "left": 64}}, False),
        ({"varlen": {"seq_lens_q": [3, 5]}}, False),
        ({"varlen": {"seq_lens_q": [4, 4]}}, False),  # token-major, even if equal
        ({"mask": _CAUSAL, "sinks": True}, False),
        ({"mask": _CAUSAL, "softcap": 30.0}, False),
    ],
)
def test_torch_sdpa_supports(body, ok):
    assert torch_sdpa.FLASH.supports(_spec(**body), "fwd", "gfx950")[0] is ok, body


def test_torch_sdpa_runs_the_backward():
    spec = _spec(mask=_CAUSAL, bwd={})
    assert torch_sdpa.FLASH.supports(spec, "bwd", "gfx950") == (True, "")


@pytest.mark.parametrize(
    "body, arch, ok",
    [
        ({"mask": _CAUSAL}, "gfx950", True),
        ({"mask": _CAUSAL}, "gfx942", True),
        ({"mask": _CAUSAL}, "gfx1250", False),
        ({"mask": _CAUSAL, "head_dim": 256}, "gfx950", False),
        ({"mask": {"type": "sliding_window", "left": 64}}, "gfx950", False),
        ({"seq_len": {"q": 64, "kv": 128}, "mask": _TOP_LEFT}, "gfx950", False),
        ({"mask": _CAUSAL, "fp8": {"kv": True}}, "gfx950", False),
        ({"mask": _CAUSAL, "scale": 0.05}, "gfx950", False),  # FlyDSL takes no scale
    ],
)
def test_flydsl_supports(body, arch, ok):
    assert flydsl.FLYDSL.supports(_spec(**body), "fwd", arch)[0] is ok, (body, arch)


@pytest.mark.parametrize(
    "body, arch, ok",
    [
        ({"mask": _CAUSAL, "head_dim": {"qk": 192, "v": 128}}, "gfx1250", True),
        ({"mask": _CAUSAL, "head_dim": {"qk": 192, "v": 128}}, "gfx950", False),
        ({"mask": _CAUSAL}, "gfx1250", False),
        ({"mask": _CAUSAL, "head_dim": {"qk": 192, "v": 128}, "dtype": "fp16"},
         "gfx1250", False),
    ],
)  # fmt: skip
def test_flydsl_gfx1250_supports(body, arch, ok):
    assert flydsl_gfx1250.FLYDSL.supports(_spec(**body), "fwd", arch)[0] is ok


def test_a_request_document_is_not_supported():
    from pathlib import Path

    from dispatch.attention_spec.inputs import load_input

    examples = (
        Path(I.__file__).resolve().parents[2]
        / "rocke/library/dispatch/attention_spec/examples"
    )
    doc = load_input(examples / "request_decode_paged.json")
    ok, why = aiter_ua.UA.supports(doc, "fwd", "gfx950")
    assert not ok and "Form B" in why
