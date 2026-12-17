# Copyright (c) Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier: MIT
"""One additive-bias layout case list, run against every rocKE caller of the rule.

``src/tests/fixtures/additive_bias_layout_cases.json`` (in the hip-kernel-provider
tree; an installed test tree carries a copy under ``hkp_packs/``, see
``hkp_pack_headers``) is the list the hipDNN packs' C++ matchers run too
(AdditiveBiasCases.hpp):
the same bias must be accepted or refused, with the same launch strides, by
every copy. Each case names a bias's dims and strides and, per addressing, the
strides the launch gets, ``"layout"`` (malformed) or ``"limit"`` (past the
addressing limit):

- ``elements``: 32-bit element offsets, the dense kernels' limit.
- ``bytes4`` / ``bytes2``: the gfx1151 kernels scale the offset to 32-bit bytes,
  for an fp32 bias and a bias in the (16-bit) query dtype.

Callers run here: the shared rule itself (``additive_bias_layout_strides``), the
dense runners' host check (``validate_dense_additive_bias``), the gfx1151
dispatch binding (``_rdna_validate_and_collect``) and the unified tuning
binding (``_tuning_additive_bias``). Torch-free: host arrays and fake tensors.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from dispatch.attention import AttentionRequest
from dispatch.attention.bindings import (
    _rdna_validate_and_collect,
    _tuning_additive_bias,
)
from kernels.common._attention_additive_bias import (
    ADDITIVE_BIAS_INDEX_LIMIT,
    additive_bias_layout_strides,
    byte_offset_bias_index_limit,
    validate_dense_additive_bias,
)
from kernels.gfx1151.wmma_fmha_decode import (
    WmmaFmhaDecodeSpec,
    resolve_wmma_fmha_decode_spec,
)
from kernels.gfx1151.wmma_fmha_fwd_v2 import WmmaFmhaFwdV2Spec
from rocke.tests.host_arrays import HostArray

from ... import hkp_pack_headers

# The installed copy first, the provider's own second. A source checkout with no
# list means it moved, which is a failure, so moving it cannot turn these into
# skips; a tree with neither skips them unless --rocke-require-hkp-pack-headers
# (given whenever the copy was installed) turns that into a failure below.
_CASES = hkp_pack_headers.find_additive_bias_cases()
assert (
    _CASES is not None or not hkp_pack_headers.source_checkout_present()
), "the shared additive-bias case list moved from src/tests/fixtures/"
_needs_cases = pytest.mark.skipif(
    _CASES is None,
    reason="the additive-bias case list is neither installed nor in a checkout",
)

# Without the list the tests below skip, and nothing here reads this stand-in.
_DOC = (
    json.loads(_CASES.read_text())
    if _CASES is not None
    else {
        "problem": dict.fromkeys(
            ("batch", "num_query_heads", "seqlen_q", "seqlen_kv"), 1
        ),
        "cases": [],
    }
)
_PROBLEM = _DOC["problem"]
_BATCH, _HEADS, _SQ, _SKV = (
    _PROBLEM["batch"],
    _PROBLEM["num_query_heads"],
    _PROBLEM["seqlen_q"],
    _PROBLEM["seqlen_kv"],
)

_ELEMENTS, _BYTES4, _BYTES2 = "elements", "bytes4", "bytes2"
_ADDRESSINGS = (_ELEMENTS, _BYTES4, _BYTES2)
# The exclusive element-index limit of each addressing.
_LIMIT = {
    _ELEMENTS: ADDITIVE_BIAS_INDEX_LIMIT,
    _BYTES4: byte_offset_bias_index_limit(4),
    _BYTES2: byte_offset_bias_index_limit(2),
}
_CASE_LIST = [(case["name"], case) for case in _DOC["cases"]]


def _expectation(case, addressing):
    """``(kind, strides)``: kind is ``accept``, ``layout`` or ``limit``."""
    expect = case["expect"]
    if isinstance(expect, dict):
        expect = expect[addressing]
    if isinstance(expect, str):
        return expect, None
    return "accept", tuple(expect)


def _outcome(call):
    """``(kind, strides)`` of what ``call()`` does: its strides, or the error's kind.
    Any other exception is a bug in the caller, so it propagates."""
    try:
        strides = call()
    except ValueError:
        return "layout", None
    except NotImplementedError:
        return "limit", None
    return "accept", tuple(strides)


def _run_every_case(addressings, run):
    """Every case under each addressing, through ``run(case, addressing)`` (its
    ``(kind, strides)``); fails with every case that disagrees with the list."""
    disagreements = []
    for name, case in _CASE_LIST:
        for addressing in addressings:
            want = _expectation(case, addressing)
            got = run(case, addressing)
            if got != want:
                disagreements.append(f"{name} [{addressing}]: got {got}, want {want}")
    assert not disagreements, "\n".join(disagreements)


def test_the_case_list_is_present_when_required(request):
    """The installed CTest entry asks for the copy it installed; without it the tests
    below would skip and the lane still pass."""
    if not request.config.getoption("--rocke-require-hkp-pack-headers"):
        pytest.skip("--rocke-require-hkp-pack-headers not given")
    assert _CASES is not None, "the additive-bias case list is not installed"


@_needs_cases
def test_the_list_holds_the_boundaries_it_claims():
    """A truncated list, or one gone stale against the limits, must not pass: the case
    that reaches exactly the last admitted element is accepted and the next is not,
    for each addressing."""
    assert len(_CASE_LIST) >= 20
    assert (_BATCH, _HEADS, _SQ, _SKV) == (2, 4, 128, 128)
    head_stride, query_stride = _SQ * _SKV, _SKV
    rest = (_SKV - 1) + (_SQ - 1) * query_stride + (_HEADS - 1) * head_stride
    by_batch_stride = {
        case["strides"][0]: case
        for _, case in _CASE_LIST
        if case["dims"] == [_BATCH, _HEADS, _SQ, _SKV]
        and case["strides"][1:] == [head_stride, query_stride, 1]
    }
    for addressing in _ADDRESSINGS:
        last_batch_stride = _LIMIT[addressing] - 1 - rest  # (B - 1) == 1
        assert last_batch_stride in by_batch_stride, addressing
        assert last_batch_stride + 1 in by_batch_stride, addressing
        kind = _expectation(by_batch_stride[last_batch_stride], addressing)[0]
        assert kind == "accept", addressing
        kind = _expectation(by_batch_stride[last_batch_stride + 1], addressing)[0]
        assert kind == "limit", addressing


@_needs_cases
def test_the_shared_rule_reads_every_case():
    def run(case, addressing):
        return _outcome(
            lambda: additive_bias_layout_strides(
                case["dims"],
                case["strides"],
                batch=_BATCH,
                num_query_heads=_HEADS,
                seqlen_q=_SQ,
                seqlen_kv=_SKV,
                index_limit=_LIMIT[addressing],
            )[0]
        )

    _run_every_case(_ADDRESSINGS, run)


@_needs_cases
def test_the_dense_runners_host_check_reads_every_case():
    """The dense runners (gfx942 and gfx950) address the bias in 32-bit elements."""
    spec = SimpleNamespace(
        use_additive_bias=True,
        batch=_BATCH,
        num_query_heads=_HEADS,
        seqlen_q=_SQ,
        seqlen_kv=_SKV,
    )

    def run(case, addressing):
        # The storage backs whatever the strides reach, so only the layout rule and
        # the limit decide.
        bias = HostArray(
            case["dims"], "fp32", strides=case["strides"], backed_elements=2**62
        )
        return _outcome(lambda: validate_dense_additive_bias(spec, bias, device=None))

    _run_every_case((_ELEMENTS,), run)


class _FakeTensor:
    """What the gfx1151 binding reads from a torch tensor: shape, strides, dtype."""

    def __init__(self, shape, stride, dtype):
        self.shape = tuple(shape)
        self._stride = tuple(stride)
        self.dtype = dtype
        self.device = SimpleNamespace(type="cuda")

    def stride(self, axis=None):
        return self._stride if axis is None else self._stride[axis]

    def data_ptr(self):
        return 0


def _packed(shape):
    strides, step = [], 1
    for extent in reversed(shape):
        strides.append(step)
        step *= extent
    return tuple(reversed(strides))


def _rdna_spec(kind, bias):
    if kind == "prefill":
        return WmmaFmhaFwdV2Spec(dtype="fp16", head_dim=64, bias=bias)
    return resolve_wmma_fmha_decode_spec(
        WmmaFmhaDecodeSpec(head_size=64, dtype="fp16", bias=bias), arch="gfx1151"
    )


@_needs_cases
def test_the_gfx1151_binding_reads_every_case():
    """The RDNA kernels scale the 32-bit element offset into a 32-bit byte offset, so an
    fp32 bias is bounded as ``bytes4`` and a bias in the (fp16) query dtype as
    ``bytes2``; both the prefill and the decode objects take the bias."""
    request = AttentionRequest(
        batch=_BATCH,
        nhead_q=_HEADS,
        nhead_k=_HEADS,
        seqlen_q=_SQ,
        seqlen_k=_SKV,
        hdim_q=64,
        hdim_v=64,
        arch="gfx1151",
        dtype="fp16",
        emit_lse=True,
    )
    qkv = (_BATCH, _SQ, _HEADS, 64)
    lse = (_BATCH, _HEADS, _SQ)
    base = {
        "q": _FakeTensor(qkv, _packed(qkv), "torch.float16"),
        "k": _FakeTensor(qkv, _packed(qkv), "torch.float16"),
        "v": _FakeTensor(qkv, _packed(qkv), "torch.float16"),
        "out": _FakeTensor(qkv, _packed(qkv), "torch.float16"),
        "lse": _FakeTensor(lse, _packed(lse), "torch.float32"),
    }
    for kind in ("prefill", "decode"):
        for addressing, bias_kind, dtype in (
            (_BYTES4, "f32", "torch.float32"),
            (_BYTES2, "q", "torch.float16"),
        ):
            spec = _rdna_spec(kind, bias_kind)

            def run(case, _addressing, spec=spec, dtype=dtype):
                tensors = dict(base)
                tensors["attn_bias"] = _FakeTensor(case["dims"], case["strides"], dtype)

                def collect():
                    values = _rdna_validate_and_collect(request, spec, tensors)
                    return tuple(
                        values[name]
                        for name in ("bias_stride_b", "bias_stride_h", "bias_stride_q")
                    )

                return _outcome(collect)

            _run_every_case((addressing,), run)


@_needs_cases
def test_the_unified_tuning_binding_reads_every_case():
    """The unified kernels index the bias in 32-bit elements. The binding's own check
    is the shared rule; the runner's validation (device, storage, the row pitch) then
    runs on the strides, and every case the rule accepts passes it."""
    request = SimpleNamespace(batch=_BATCH, nhead_q=_HEADS, seqlen_q=_SQ, seqlen_k=_SKV)
    problem = SimpleNamespace(
        use_additive_bias=True,
        num_seqs=_BATCH,
        num_query_heads=_HEADS,
        max_seqlen_q=_SQ,
        max_seqlen_k=_SKV,
    )

    def run(case, addressing):
        bias = HostArray(
            case["dims"], "fp32", strides=case["strides"], backed_elements=2**62
        )

        def bind():
            kwargs = _tuning_additive_bias(request, problem, {"attn_bias": bias})
            return (
                kwargs["additive_bias_batch_stride"],
                kwargs["additive_bias_head_stride"],
                kwargs["additive_bias_sq_stride"],
            )

        return _outcome(bind)

    _run_every_case((_ELEMENTS,), run)
