# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Pure-CPU, provider-free tests for the SDPA backward routing:
``_grad_route`` and ``_operand_route`` (every reason), ``_math_forced``,
``_needs_do_copy``, ``_needs_restride``, ``_self_overlaps``,
``_dense_non_overlapping``, ``_dropout_advance`` and ``_unpack_philox``. All are
module-level pure functions taking duck-typed tensors / plain values, so they run
with fakes -- no GPU, no provider ``.so``. A few tests drive the real
``torch.autograd.Function`` (``_sdpa_autograd_fn``) against a stub override whose
``_execute`` never touches hipDNN, using the real CPU ``torch`` the test venv
provides, and ``SdpaOverride._call`` against fake CUDA-like tensors.
"""

import inspect
import logging
import math
import threading

import pytest
import torch
import torch.utils.checkpoint as _checkpoint

from types import SimpleNamespace

from hipdnn_torch.sdpa import (
    NotApplicable,
    SdpaOverride,
    _autocast_cast_needed,
    _BIAS_UID,
    _cached_decline,
    _compact_strides,
    _dense_non_overlapping,
    _dropout_advance,
    _grad_graph_keys,
    _grad_route,
    _has_gaps,
    _K_UID,
    _math_forced,
    _needs_do_copy,
    _needs_restride,
    _O_UID,
    _OFFSET_UID,
    _operand_route,
    _output_layout,
    _plain_graph_key,
    _Q_UID,
    _reraise_checkpoint_stop,
    _SEED_UID,
    _sdpa_autograd_fn,
    _self_overlaps,
    _STATS_UID,
    _unpack_philox,
    _V_UID,
    _view_strides,
)


def _contig_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


class _FakeTensor:
    """Minimal duck-typed tensor: just the attributes ``_grad_route`` reads."""

    def __init__(self, shape, stride=None, requires_grad=False, ptr=16, floating=True):
        self._shape = tuple(shape)
        self._stride = tuple(stride) if stride is not None else _contig_strides(shape)
        self.requires_grad = requires_grad
        self._ptr = ptr
        self._floating = floating

    @property
    def shape(self):
        return self._shape

    def stride(self, i=None):
        return self._stride if i is None else self._stride[i]

    def data_ptr(self):
        return self._ptr

    def is_floating_point(self):
        return self._floating


# A valid [B, Hq, Sq, D] query/key/value: last stride 1, seq stride >= D, aligned.
_QKV_SHAPE = (2, 8, 128, 64)


def _qkv(requires_grad=False):
    return (
        _FakeTensor(_QKV_SHAPE, requires_grad=requires_grad),
        _FakeTensor(_QKV_SHAPE),
        _FakeTensor(_QKV_SHAPE),
    )


def _route_kwargs(**overrides):
    base = dict(
        grad_enabled=False,
        deterministic=False,
        warn_only=False,
        capturing=False,
        compiling=False,
        math_forced=False,
    )
    base.update(overrides)
    return base


def _operand_kwargs(**overrides):
    base = dict(sdp_choice=None, ck_preferred=False)
    base.update(overrides)
    return base


# --------------------------------------------------------------------------- #
# _grad_route: plain / grad routes                                            #
# --------------------------------------------------------------------------- #
def test_grad_route_not_eligible_is_plain():
    q, k, v = _qkv()
    route, reason = _grad_route(q, k, v, None, 0.0, **_route_kwargs())
    assert route == "plain"
    assert reason == ""


def test_grad_route_qkv_requires_grad_routes_grad():
    q, k, v = _qkv(requires_grad=True)
    route, reason = _grad_route(q, k, v, None, 0.0, **_route_kwargs(grad_enabled=True))
    assert route == "grad"
    assert reason == ""


def test_grad_route_requires_grad_without_grad_mode_is_plain():
    # q.requires_grad can stay True under no_grad (param tensors); grad mode off
    # alone must not make a p==0 call grad-eligible.
    q, k, v = _qkv(requires_grad=True)
    route, reason = _grad_route(q, k, v, None, 0.0, **_route_kwargs(grad_enabled=False))
    assert route == "plain"
    assert reason == ""


def test_grad_route_dropout_alone_is_grad_eligible():
    q, k, v = _qkv()
    route, reason = _grad_route(q, k, v, None, 0.1, **_route_kwargs(grad_enabled=False))
    assert route == "grad"
    assert reason == ""


# --------------------------------------------------------------------------- #
# _grad_route: one case per host-only native reason                           #
# --------------------------------------------------------------------------- #
def test_grad_route_compile_tracing():
    q, k, v = _qkv(requires_grad=True)
    route, reason = _grad_route(
        q, k, v, None, 0.0, **_route_kwargs(grad_enabled=True, compiling=True)
    )
    assert (route, reason) == ("native", "compile: tracing")


def test_grad_route_mask_requires_grad_even_if_qkv_do_not():
    q, k, v = _qkv(requires_grad=False)
    mask = _FakeTensor((128, 128), requires_grad=True, floating=True)
    route, reason = _grad_route(q, k, v, mask, 0.0, **_route_kwargs(grad_enabled=True))
    assert (route, reason) == ("native", "grad: attn_mask requires grad")


def test_grad_route_mask_requires_grad_at_dropout_whatever_grad_mode():
    q, k, v = _qkv(requires_grad=False)
    mask = _FakeTensor((128, 128), requires_grad=True, floating=True)
    route, reason = _grad_route(q, k, v, mask, 0.1, **_route_kwargs(grad_enabled=False))
    assert (route, reason) == ("native", "grad: attn_mask requires grad")


def test_grad_route_mask_requires_grad_override_wins_over_mask_attribute():
    # Simulates autocast's differentiable .to() cast under no_grad: the cast
    # copy's own requires_grad reads False even though the user's original
    # mask carries it. The caller-supplied override must still force native,
    # not the (stale) attribute on the tensor actually passed in -- otherwise
    # a reentrant checkpoint's no-grad first pass would route differently
    # from its grad-enabled recompute.
    q, k, v = _qkv(requires_grad=False)
    mask = _FakeTensor((128, 128), requires_grad=False, floating=True)
    route, reason = _grad_route(
        q, k, v, mask, 0.0, **_route_kwargs(grad_enabled=True, mask_requires_grad=True)
    )
    assert (route, reason) == ("native", "grad: attn_mask requires grad")


def test_grad_route_mask_requires_grad_override_false_does_not_force_native():
    q, k, v = _qkv(requires_grad=True)
    mask = _FakeTensor((128, 128), requires_grad=True, floating=True)
    route, reason = _grad_route(
        q, k, v, mask, 0.0, **_route_kwargs(grad_enabled=True, mask_requires_grad=False)
    )
    assert route == "grad"
    assert reason == ""


def test_grad_route_bool_mask_never_requires_grad_check():
    # A bool mask cannot require grad (torch disallows it); is_floating_point()
    # False means the requires_grad branch is never evaluated for it either way.
    q, k, v = _qkv(requires_grad=True)
    mask = _FakeTensor((128, 128), requires_grad=False, floating=False)
    route, reason = _grad_route(q, k, v, mask, 0.0, **_route_kwargs(grad_enabled=True))
    assert route == "grad"
    assert reason == ""


def test_grad_route_deterministic_algorithms():
    q, k, v = _qkv(requires_grad=True)
    route, reason = _grad_route(
        q,
        k,
        v,
        None,
        0.0,
        **_route_kwargs(grad_enabled=True, deterministic=True, warn_only=False),
    )
    assert (route, reason) == ("native", "grad: deterministic algorithms")


def test_grad_route_deterministic_warn_only_still_routes():
    q, k, v = _qkv(requires_grad=True)
    route, reason = _grad_route(
        q,
        k,
        v,
        None,
        0.0,
        **_route_kwargs(grad_enabled=True, deterministic=True, warn_only=True),
    )
    assert route == "grad"
    assert reason == ""


def test_grad_route_deterministic_at_dropout_whatever_grad_mode():
    # Mirrors the mask-requires-grad precedent: at p > 0 a reentrant
    # checkpoint's no-grad first pass and its grad-enabled recompute must
    # decide identically, so deterministic mode forces native regardless of
    # grad_enabled whenever dropout_p > 0.
    q, k, v = _qkv()
    route, reason = _grad_route(
        q,
        k,
        v,
        None,
        0.1,
        **_route_kwargs(grad_enabled=False, deterministic=True, warn_only=False),
    )
    assert (route, reason) == ("native", "grad: deterministic algorithms")


def test_grad_route_deterministic_plain_call_unaffected():
    # p == 0, grad mode off, nothing requires grad: never grad-eligible in
    # the first place, so the deterministic check is never reached.
    q, k, v = _qkv()
    route, reason = _grad_route(
        q,
        k,
        v,
        None,
        0.0,
        **_route_kwargs(grad_enabled=False, deterministic=True, warn_only=False),
    )
    assert route == "plain"
    assert reason == ""


@pytest.mark.parametrize("dropout_p", [0.0, 0.1])
def test_grad_route_math_forced_grad_call_goes_native(dropout_p):
    # sdpa_kernel(SDPBackend.MATH): native math is twice differentiable, the
    # once_differentiable hipDNN backward is not, so double backward
    # (create_graph=True) must stay native -- at p == 0 as well, where no
    # _fused_sdp_choice query happens.
    q, k, v = _qkv(requires_grad=True)
    route, reason = _grad_route(
        q,
        k,
        v,
        None,
        dropout_p,
        **_route_kwargs(grad_enabled=True, math_forced=True),
    )
    assert (route, reason) == ("native", "sdpa_kernel forces MATH")


def test_grad_route_math_forced_plain_call_unaffected():
    q, k, v = _qkv()
    route, reason = _grad_route(q, k, v, None, 0.0, **_route_kwargs(math_forced=True))
    assert (route, reason) == ("plain", "")


def test_grad_route_dropout_stream_capturing():
    q, k, v = _qkv()
    route, reason = _grad_route(q, k, v, None, 0.1, **_route_kwargs(capturing=True))
    assert (route, reason) == ("native", "dropout: stream capturing")


def test_grad_route_capturing_at_p0_still_routes_grad():
    q, k, v = _qkv(requires_grad=True)
    route, reason = _grad_route(
        q, k, v, None, 0.0, **_route_kwargs(grad_enabled=True, capturing=True)
    )
    assert (route, reason) == ("grad", "")


# --------------------------------------------------------------------------- #
# _math_forced: read from the public enable flags                             #
# --------------------------------------------------------------------------- #
def _flags_torch(flash=True, mem_efficient=True, cudnn=True, **extra):
    cuda = dict(
        flash_sdp_enabled=lambda: flash,
        mem_efficient_sdp_enabled=lambda: mem_efficient,
        cudnn_sdp_enabled=lambda: cudnn,
        math_sdp_enabled=lambda: True,
    )
    cuda.update(extra)
    return SimpleNamespace(backends=SimpleNamespace(cuda=SimpleNamespace(**cuda)))


def test_math_forced_when_every_fused_backend_disabled():
    assert _math_forced(_flags_torch(False, False, False)) is True


@pytest.mark.parametrize("enabled", ["flash", "mem_efficient", "cudnn"])
def test_math_forced_false_while_any_fused_backend_enabled(enabled):
    flags = dict(flash=False, mem_efficient=False, cudnn=False)
    flags[enabled] = True
    assert _math_forced(_flags_torch(**flags)) is False


def test_math_forced_missing_probe_is_not_forced():
    # An older torch without a probe cannot tell: never read as disabled.
    fake = _flags_torch(False, False, False)
    del fake.backends.cuda.cudnn_sdp_enabled
    assert _math_forced(fake) is False


def test_math_forced_raising_probe_is_not_forced():
    def boom():
        raise RuntimeError("probe failed")

    fake = _flags_torch(False, False, False, cudnn_sdp_enabled=boom)
    assert _math_forced(fake) is False


# --------------------------------------------------------------------------- #
# _operand_route: one case per operand-stage native reason                    #
# --------------------------------------------------------------------------- #
def test_operand_route_operand_stride():
    # Key's last-dim stride != 1 (a transposed-last-axis view): the "rows must
    # not alias" guard (head-dim stride 1, seq stride >= D).
    q, _, v = _qkv(requires_grad=True)
    bad_key = _FakeTensor(_QKV_SHAPE, stride=(65536, 64, 1, 128))
    route, reason = _operand_route(q, bad_key, v, None, 0.0, **_operand_kwargs())
    assert (route, reason) == ("native", "operand: stride")


def test_operand_route_operand_stride_seq_alias():
    # Last stride is 1, but the seq stride (< D) would make rows alias.
    q, _, v = _qkv(requires_grad=True)
    bad_key = _FakeTensor(_QKV_SHAPE, stride=(65536, 64, 32, 1))
    route, reason = _operand_route(q, bad_key, v, None, 0.0, **_operand_kwargs())
    assert (route, reason) == ("native", "operand: stride")


def test_operand_route_operand_pointer_not_aligned():
    q, k, v = _qkv(requires_grad=True)
    v._ptr = 17
    route, reason = _operand_route(q, k, v, None, 0.0, **_operand_kwargs())
    assert (route, reason) == ("native", "operand: pointer not 16-byte aligned")


def test_operand_route_float_mask_misaligned_pointer():
    q, k, v = _qkv(requires_grad=True)
    mask = _FakeTensor((128, 128), floating=True, ptr=18)
    route, reason = _operand_route(q, k, v, mask, 0.0, **_operand_kwargs())
    assert (route, reason) == ("native", "operand: pointer not 16-byte aligned")


def test_operand_route_bool_mask_pointer_never_checked():
    # A bool mask is materialized fresh before use (always aligned); its own
    # pointer is irrelevant and must not spuriously decline the call.
    q, k, v = _qkv(requires_grad=True)
    mask = _FakeTensor((128, 128), floating=False, ptr=17)
    route, reason = _operand_route(q, k, v, mask, 0.0, **_operand_kwargs())
    assert route == "grad"
    assert reason == ""


def test_operand_route_dropout_cannot_mirror_rng_advance():
    q, k, v = _qkv()
    route, reason = _operand_route(
        q, k, v, None, 0.1, **_operand_kwargs(sdp_choice=None)
    )
    assert (route, reason) == ("native", "dropout: cannot mirror native RNG advance")


def test_operand_route_dropout_ck_flash_preferred():
    q, k, v = _qkv()
    route, reason = _operand_route(
        q, k, v, None, 0.1, **_operand_kwargs(sdp_choice="FLASH", ck_preferred=True)
    )
    assert (route, reason) == ("native", "dropout: CK flash preferred")


def test_operand_route_dropout_native_math_backend():
    q, k, v = _qkv()
    route, reason = _operand_route(
        q, k, v, None, 0.1, **_operand_kwargs(sdp_choice="MATH")
    )
    assert (route, reason) == ("native", "dropout: native math backend")


@pytest.mark.parametrize("choice", ["FLASH", "EFFICIENT", "CUDNN"])
def test_operand_route_dropout_mirrorable_backend_routes_grad(choice):
    q, k, v = _qkv()
    route, reason = _operand_route(
        q, k, v, None, 0.1, **_operand_kwargs(sdp_choice=choice)
    )
    assert route == "grad"
    assert reason == ""


# A packed-QKV slice in BSHD memory order: rows are 3x wider than D (gaps), no overlap.
_GAPPED_STRIDE = (196608, 64, 1536, 1)
_OVERLAPPING_STRIDES = {
    "zero-batch": (0, 8192, 64, 1),
    "zero-head": (65536, 0, 64, 1),
    "overlapping-batch-head": (8192, 8192, 64, 1),
}


@pytest.mark.parametrize("which", range(3))
@pytest.mark.parametrize(
    "strides", list(_OVERLAPPING_STRIDES.values()), ids=list(_OVERLAPPING_STRIDES)
)
def test_operand_route_self_overlapping_operand_declines(which, strides):
    # Backward restrides a saved operand into a fresh buffer with the declared
    # strides; an overlapping layout cannot be written, so it goes native up front.
    operands = list(_qkv(requires_grad=True))
    operands[which] = _FakeTensor(_QKV_SHAPE, stride=strides, requires_grad=True)
    route, reason = _operand_route(*operands, None, 0.0, **_operand_kwargs())
    assert (route, reason) == ("native", "grad: operand self-overlaps")


def test_grad_route_self_overlapping_operand_plain_call_unaffected():
    # The overlap decline lives in the operand stage, which a plain call never
    # reaches.
    q, k, v = _qkv()
    k = _FakeTensor(_QKV_SHAPE, stride=_OVERLAPPING_STRIDES["zero-head"])
    route, reason = _grad_route(q, k, v, None, 0.0, **_route_kwargs())
    assert (route, reason) == ("plain", "")


def test_operand_route_gapped_operand_routes_grad():
    q, k, v = _qkv(requires_grad=True)
    q = _FakeTensor(_QKV_SHAPE, stride=_GAPPED_STRIDE, requires_grad=True)
    route, reason = _operand_route(q, k, v, None, 0.0, **_operand_kwargs())
    assert (route, reason) == ("grad", "")


def test_operand_route_size1_zero_stride_axis_routes_grad():
    q, k, v = _qkv(requires_grad=True)
    q = _FakeTensor((1, 8, 128, 64), stride=(0, 8192, 64, 1), requires_grad=True)
    route, reason = _operand_route(q, k, v, None, 0.0, **_operand_kwargs())
    assert (route, reason) == ("grad", "")


def test_operand_route_broadcast_float_mask_routes_grad():
    # An expanded additive mask (stride 0 on batch/head) is restrided with its
    # zero strides kept, so it does not decline.
    q, k, v = _qkv(requires_grad=True)
    mask = _FakeTensor((2, 8, 128, 128), stride=(0, 0, 128, 1))
    route, reason = _operand_route(q, k, v, mask, 0.0, **_operand_kwargs())
    assert (route, reason) == ("grad", "")


def test_operand_route_overlapping_float_mask_declines():
    q, k, v = _qkv(requires_grad=True)
    mask = _FakeTensor((2, 8, 128, 128), stride=(128, 128, 128, 1))
    route, reason = _operand_route(q, k, v, mask, 0.0, **_operand_kwargs())
    assert (route, reason) == ("native", "grad: operand self-overlaps")


def test_operand_route_overlapping_bool_mask_never_checked():
    # A bool mask is materialized into a fresh dense bias before use.
    q, k, v = _qkv(requires_grad=True)
    mask = _FakeTensor((2, 8, 128, 128), stride=(0, 0, 128, 1), floating=False)
    route, reason = _operand_route(q, k, v, mask, 0.0, **_operand_kwargs())
    assert (route, reason) == ("grad", "")


# --------------------------------------------------------------------------- #
# _dense_non_overlapping: the layouts whose .to() copy keeps their strides    #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "shape, stride, expected",
    [
        ((2, 8, 128, 64), (65536, 8192, 64, 1), True),  # contiguous BHSD
        ((2, 8, 128, 64), (65536, 64, 512, 1), True),  # BSHD view, dense
        ((2, 8, 128, 64), _GAPPED_STRIDE, False),  # packed-QKV slice: gaps
        ((2, 8, 128, 64), (65536, 0, 64, 1), False),  # expanded head: overlap
        ((1, 8, 128, 64), (0, 8192, 64, 1), True),  # size-1 axis stride ignored
    ],
)
def test_dense_non_overlapping(shape, stride, expected):
    assert _dense_non_overlapping(shape, stride) is expected


# --------------------------------------------------------------------------- #
# _needs_do_copy                                                              #
# --------------------------------------------------------------------------- #
def test_needs_do_copy_identical_layout_no_copy():
    o_stride = (65536, 8192, 64, 1)
    assert _needs_do_copy((2, 8, 128, 64), o_stride, o_stride, 16) is False


def test_needs_do_copy_size1_axis_difference_ignored():
    # A size-1 batch axis with a different stride does not force a copy: only
    # extent > 1 axes are compared.
    do_stride = (999, 8192, 64, 1)
    o_stride = (65536, 8192, 64, 1)
    assert _needs_do_copy((1, 8, 128, 64), do_stride, o_stride, 16) is False


def test_needs_do_copy_zero_stride_self_overlap():
    do_stride = (65536, 0, 64, 1)  # broadcast heads: stride 0 on extent > 1
    o_stride = (65536, 8192, 64, 1)
    assert _needs_do_copy((2, 8, 128, 64), do_stride, o_stride, 16) is True


def test_needs_do_copy_misaligned_pointer():
    o_stride = (65536, 8192, 64, 1)
    assert _needs_do_copy((2, 8, 128, 64), o_stride, o_stride, 17) is True


def test_needs_do_copy_differing_stride():
    do_stride = (65536, 64, 512, 1)  # BSHD view instead of O's BHSD
    o_stride = (65536, 8192, 64, 1)
    assert _needs_do_copy((2, 8, 128, 64), do_stride, o_stride, 16) is True


def test_needs_do_copy_gapped_declared_stride_matching_no_copy():
    assert _needs_do_copy((2, 8, 128, 64), _GAPPED_STRIDE, _GAPPED_STRIDE, 16) is False


def test_needs_do_copy_gapped_declared_stride_dense_operand_copies():
    dense = (65536, 8192, 64, 1)
    assert _needs_do_copy((2, 8, 128, 64), dense, _GAPPED_STRIDE, 16) is True


def test_needs_restride_misaligned_pointer_with_matching_strides():
    assert _needs_restride((2, 8, 128, 64), _GAPPED_STRIDE, _GAPPED_STRIDE, 24) is True


def test_needs_restride_zero_declared_stride_matching_no_copy():
    # A broadcast mask declared with stride 0 and saved the same way needs no copy;
    # only dO treats a zero stride as self-overlap.
    zero = (0, 0, 128, 1)
    assert _needs_restride((2, 8, 128, 128), zero, zero, 16) is False


# Shapes [B, H, S, D] = [2, 2, 4, 8]: a dense BSHD storage transposed to BHSD, and
# one slice of a packed [B, S, 3, H, D] QKV buffer transposed the same way.
_BSHD_T_STRIDE = (64, 8, 16, 1)
_PACKED_SLICE_STRIDE = (192, 8, 48, 1)


@pytest.mark.parametrize(
    "shape, stride, expected",
    [
        ((2, 2, 4, 4), (0, 0, 4, 1), False),  # stride-0 broadcast axes
        ((1, 4, 8), (999, 8, 1), False),  # a size-1 axis with any stride
        ((2, 2, 4, 8), _BSHD_T_STRIDE, False),  # dense transpose: reordered only
        ((2, 2, 4, 8), _PACKED_SLICE_STRIDE, True),  # packed QKV slice: gaps
        ((2, 2, 4, 3), (24, 12, 3, 1), False),  # contiguous
    ],
    ids=["stride0", "size1", "bshd-transpose", "packed-slice", "contiguous"],
)
def test_has_gaps(shape, stride, expected):
    assert _has_gaps(shape, stride) is expected


def test_has_gaps_matches_real_packed_and_transposed_views():
    packed = torch.empty(2, 4, 3, 2, 8)[:, :, 1].transpose(1, 2)
    dense = torch.empty(2, 4, 2, 8).transpose(1, 2)
    assert tuple(packed.stride()) == _PACKED_SLICE_STRIDE
    assert tuple(dense.stride()) == _BSHD_T_STRIDE
    assert _has_gaps(tuple(packed.shape), tuple(packed.stride())) is True
    assert _has_gaps(tuple(dense.shape), tuple(dense.stride())) is False


@pytest.mark.parametrize(
    "shape, declared, expected",
    [
        # A stride-0 axis of extent > 1 keeps stride 0 and counts as extent 1.
        ((2, 2, 4, 4), (0, 0, 4, 1), (0, 0, 4, 1)),
        ((2, 3, 4, 4), (0, 16, 4, 1), (0, 16, 4, 1)),
        ((2, 3, 4, 4), (48, 0, 4, 1), (16, 0, 4, 1)),
        # A size-1 axis is never treated as broadcast, whatever its stride.
        ((1, 4, 8), (999, 8, 1), (32, 8, 1)),
        ((1, 4, 8), (0, 8, 1), (32, 8, 1)),
        # Dense transpose and packed slice both compact to row-major [B, H, S, D].
        ((2, 2, 4, 8), _BSHD_T_STRIDE, (64, 32, 8, 1)),
        ((2, 2, 4, 8), _PACKED_SLICE_STRIDE, (64, 32, 8, 1)),
    ],
    ids=[
        "stride0-outer",
        "stride0-batch",
        "stride0-head",
        "size1",
        "size1-stride0",
        "bshd-transpose",
        "packed-slice",
    ],
)
def test_compact_strides(shape, declared, expected):
    assert _compact_strides(shape, declared) == expected


@pytest.mark.parametrize(
    "shape, stride, broadcast_ok, expected",
    [
        ((2, 8, 128, 64), (65536, 8192, 64, 1), False, False),
        ((2, 8, 128, 64), _GAPPED_STRIDE, False, False),
        ((2, 8, 128, 64), (0, 8192, 64, 1), False, True),
        ((1, 8, 128, 64), (0, 8192, 64, 1), False, False),
        ((2, 8, 128, 64), (8192, 8192, 64, 1), False, True),
        ((2, 8, 128, 64), (0, 8192, 64, 1), True, False),
        ((2, 8, 128, 64), (0, 8192, 8192, 1), True, True),
    ],
)
def test_self_overlaps(shape, stride, broadcast_ok, expected):
    assert _self_overlaps(shape, stride, broadcast_ok=broadcast_ok) is expected


# --------------------------------------------------------------------------- #
# _dropout_advance                                                            #
# --------------------------------------------------------------------------- #
def test_dropout_advance_flash_uses_hq_times_32():
    # b=2, Hq=8: FLASH advances by 32 per (b, Hq), whatever Hkv is in a GQA call
    # (not an argument here at all -- the caller is responsible for passing Hq).
    assert _dropout_advance("FLASH", 2, 8, 128, 128) == 2 * 8 * 32


@pytest.mark.parametrize("choice", ["EFFICIENT", "CUDNN"])
def test_dropout_advance_efficient_cudnn_uses_full_product(choice):
    assert _dropout_advance(choice, 2, 8, 128, 128) == 2 * 8 * 128 * 128


def test_dropout_advance_math_is_none():
    assert _dropout_advance("MATH", 2, 8, 128, 128) is None


def test_dropout_advance_unknown_choice_is_none():
    assert _dropout_advance(None, 2, 8, 128, 128) is None


def test_dropout_advance_rounds_up_to_multiple_of_4():
    # b*hq*sq*skv = 1*1*3*1 = 3 -> rounds up to 4.
    assert _dropout_advance("EFFICIENT", 1, 1, 3, 1) == 4
    # Already a multiple of 4: unchanged.
    assert _dropout_advance("EFFICIENT", 1, 1, 4, 1) == 4


# --------------------------------------------------------------------------- #
# _unpack_philox                                                              #
# --------------------------------------------------------------------------- #
class _FakeInt64Tensor:
    def __init__(self, value):
        self._value = value

    def item(self):
        return self._value


def test_unpack_philox_3tuple():
    state = (_FakeInt64Tensor(12345), _FakeInt64Tensor(100), _FakeInt64Tensor(0))
    assert _unpack_philox(state) == (12345, 100)


def test_unpack_philox_intragraph_added_to_offset():
    state = (_FakeInt64Tensor(12345), _FakeInt64Tensor(100), _FakeInt64Tensor(7))
    assert _unpack_philox(state) == (12345, 107)


def test_unpack_philox_signed_seed_preserved():
    # A seed whose bit pattern is negative as a signed int64 must come back
    # exactly as given, not reinterpreted as unsigned.
    negative_seed = -1234567890123456789
    state = (_FakeInt64Tensor(negative_seed), _FakeInt64Tensor(0), _FakeInt64Tensor(0))
    seed, offset = _unpack_philox(state)
    assert seed == negative_seed
    assert offset == 0


# --------------------------------------------------------------------------- #
# _draw_dropout_state / _dropout_tensors: draw split from allocation           #
# --------------------------------------------------------------------------- #
class _FakePhiloxGenerator:
    """Stands in for a CUDA generator whose ``philox_state`` works."""

    def __init__(self, seed, offset, intragraph=0):
        self._seed = seed
        self._offset = offset
        self._intragraph = intragraph
        self.philox_calls = []

    def philox_state(self, inc):
        self.philox_calls.append(inc)
        return (
            _FakeInt64Tensor(self._seed),
            _FakeInt64Tensor(self._offset),
            _FakeInt64Tensor(self._intragraph),
        )


class _FakeFallbackGenerator:
    """Stands in for a generator with no ``philox_state`` (older torch): the
    ``initial_seed()`` / ``get_offset()`` / ``set_offset()`` path."""

    def __init__(self, seed, offset):
        self._seed = seed
        self._offset = offset

    def initial_seed(self):
        return self._seed

    def get_offset(self):
        return self._offset

    def set_offset(self, value):
        self._offset = value


class _RaisingTorch:
    """A ``torch`` stand-in whose allocation (``full``) always fails, so
    ``_dropout_tensors`` can be exercised without a real device."""

    int64 = "int64"

    @staticmethod
    def full(shape, value, dtype=None, device=None):
        raise RuntimeError("out of memory")


def test_draw_dropout_state_philox_path_returns_pre_increment_offset():
    gen = _FakePhiloxGenerator(seed=42, offset=100)
    ov = SdpaOverride()
    seed, offset, offset_before = ov._draw_dropout_state(gen, "EFFICIENT", 1, 1, 4, 4)
    assert seed == 42
    assert offset == 100
    assert offset_before == 100  # philox_state's own pre-increment value
    assert gen.philox_calls == [_dropout_advance("EFFICIENT", 1, 1, 4, 4)]


def test_draw_dropout_state_fallback_path_advances_generator():
    gen = _FakeFallbackGenerator(seed=7, offset=100)
    ov = SdpaOverride()
    inc = _dropout_advance("EFFICIENT", 1, 1, 4, 4)
    seed, offset, offset_before = ov._draw_dropout_state(gen, "EFFICIENT", 1, 1, 4, 4)
    assert seed == 7
    assert offset == 100
    assert offset_before == 100
    assert gen._offset == 100 + inc  # committed the advance


def test_draw_dropout_state_fallback_reinterprets_large_seed_as_signed():
    # initial_seed() can return the seed as an unsigned 64-bit value; the
    # seed tensor set_dropout takes is signed int64.
    huge_unsigned_seed = (1 << 63) + 12345
    gen = _FakeFallbackGenerator(seed=huge_unsigned_seed, offset=0)
    ov = SdpaOverride()
    seed, offset, offset_before = ov._draw_dropout_state(gen, "EFFICIENT", 1, 1, 4, 4)
    assert seed == huge_unsigned_seed - (1 << 64)
    assert -(1 << 63) <= seed < (1 << 63)


def test_draw_dropout_state_philox_path_seed_already_signed_unchanged():
    # The philox_state path never reinterprets: a value already out of signed
    # range there would be a torch bug, not something to "fix" here.
    gen = _FakePhiloxGenerator(seed=-5, offset=0)
    ov = SdpaOverride()
    seed, _offset, _offset_before = ov._draw_dropout_state(gen, "EFFICIENT", 1, 1, 4, 4)
    assert seed == -5


# --------------------------------------------------------------------------- #
# _reraise_checkpoint_stop: let torch.utils.checkpoint's early-stop signal     #
# through any broad except Exception on the SDPA path                        #
# --------------------------------------------------------------------------- #
class _FakeStopRecomputationError(Exception):
    pass


def _fake_torch_with_checkpoint(stop_cls):
    class _FakeCheckpointModule:
        _StopRecomputationError = stop_cls

    class _FakeUtils:
        checkpoint = _FakeCheckpointModule

    class _FakeTorch:
        utils = _FakeUtils

    return _FakeTorch


def test_reraise_checkpoint_stop_lets_the_signal_through():
    fake_torch = _fake_torch_with_checkpoint(_FakeStopRecomputationError)
    with pytest.raises(_FakeStopRecomputationError):
        try:
            raise _FakeStopRecomputationError("early stop")
        except Exception as caught:  # noqa: BLE001 -- mirrors the real call sites
            _reraise_checkpoint_stop(fake_torch, caught)


def test_reraise_checkpoint_stop_ignores_other_exceptions():
    fake_torch = _fake_torch_with_checkpoint(_FakeStopRecomputationError)
    ex = RuntimeError("an ordinary hipDNN failure")
    _reraise_checkpoint_stop(fake_torch, ex)  # must not raise


def test_reraise_checkpoint_stop_tolerates_missing_checkpoint_module():
    # torch.utils.checkpoint may never have been imported (no checkpoint used):
    # the guard must not crash looking for a class that was never defined.
    class _FakeUtilsNoCheckpoint:
        pass

    class _FakeTorchNoCheckpoint:
        utils = _FakeUtilsNoCheckpoint

    _reraise_checkpoint_stop(
        _FakeTorchNoCheckpoint, RuntimeError("boom")
    )  # must not raise


# --------------------------------------------------------------------------- #
# Function.forward: a successful execute is counted even when a             #
# non-reentrant torch.utils.checkpoint recompute stops right after it        #
# --------------------------------------------------------------------------- #
_BWD_GRAPH_SIGNATURE = inspect.signature(SdpaOverride._bwd_graph)


def _as_tuples(value):
    """``value`` with every list and tuple in it, nested ones included, a tuple."""
    if isinstance(value, (list, tuple)):
        return tuple(_as_tuples(item) for item in value)
    return value


def _bwd_graph_args(*args, **kwargs):
    """One ``SdpaOverride._bwd_graph(...)`` call's arguments by parameter name
    (positional and keyword alike), every list or tuple as a tuple."""
    bound = _BWD_GRAPH_SIGNATURE.bind(None, *args, **kwargs)
    return {
        name: _as_tuples(value)
        for name, value in bound.arguments.items()
        if name != "self"
    }


class _FakeOverride:
    """Stands in for SdpaOverride: records note_aot/note_native calls; its
    ``_execute`` "succeeds" without touching hipDNN, and ``_cached_graph`` records
    the key, calls ``build()`` and returns a fake entry. ``_bwd_graph``, the
    builder the compact backward graph's ``build()`` calls, records its arguments
    by name in ``bwd_graph_calls`` (:func:`_bwd_graph_args`).

    ``decline_build`` makes ``_cached_graph`` raise ``NotApplicable`` after the
    build (a graph no engine claims); ``fail_engines`` names the entries whose
    ``_execute`` raises ``NotApplicable``. ``executed`` lists every executed
    entry's engine, failed ones included; ``variants`` holds the successful
    executes' variant packs."""

    def __init__(self, decline_build=False, fail_engines=()):
        self.aot_calls = []
        self.native_calls = []
        self.variants = []
        self.graph_keys = []
        self.bwd_graph_calls = []
        self.executed = []
        self.decline_build = decline_build
        self.fail_engines = frozenset(fail_engines)

    def _cached_graph(self, key, build, describe, device):
        self.graph_keys.append(key)
        build()
        if self.decline_build:
            raise NotApplicable("check_support: declined")
        return {"engine": "fake_bwd_contig"}

    def _bwd_graph(self, *args, **kwargs):
        self.bwd_graph_calls.append(_bwd_graph_args(*args, **kwargs))
        return SimpleNamespace()

    def _execute(self, entry, variant_pack, device):
        self.executed.append(entry["engine"])
        if entry["engine"] in self.fail_engines:
            raise NotApplicable("execute: boom")
        self.variants.append(dict(variant_pack))

    def note_aot(self, key, engine, **extras):
        self.aot_calls.append((key, engine, dict(extras)))

    def note_native(self, key, reason, level=None):
        self.native_calls.append((key, reason))


class _FailingExecuteOverride(_FakeOverride):
    def _execute(self, entry, variant_pack, device):
        raise NotApplicable("execute: boom")


def _fake_fn_payload(ov, recompute=False):
    return {
        "ov": ov,
        "entry_fwd": {"engine": "fake_fwd"},
        "entry_bwd": {"engine": "fake_bwd"},
        "alloc_dims": [2, 2],
        "inverse": [0, 1],
        "o_dtype": torch.float32,
        "o_view_stride": (2, 1),
        "stats_dims": (2, 1, 1, 1),
        "dropout_p": 0.0,
        "is_causal": False,
        "scale": 1.0,
        "enable_gqa": False,
        "real": None,
        "grad_key": "grad x",
        "bwd_key": "bwd x",
        "mask_extras": {},
        "recompute": recompute,
        "dq_layout": ([2, 2], [0, 1]),
        "dk_layout": ([2, 2], [0, 1]),
        "dv_layout": ([2, 2], [0, 1]),
        "q_stride": (2, 1),
        "k_stride": (2, 1),
        "v_stride": (2, 1),
        "bias_stride": None,
    }


def test_function_forward_counts_execute_before_checkpoint_stop_signal():
    # A non-reentrant checkpoint recompute can stop right after this op's
    # saved tensors satisfy every weak holder: the saved-tensor pack hook
    # raises _StopRecomputationError from inside ctx.save_for_backward, after
    # the (stubbed) hipDNN forward already "executed". The execution must
    # still be counted -- not lost to the signal propagating out uncounted.
    ov = _FakeOverride()
    fn_cls = _sdpa_autograd_fn(torch)
    payload = _fake_fn_payload(ov)
    q = torch.randn(2, 2, requires_grad=True)
    k = torch.randn(2, 2, requires_grad=True)
    v = torch.randn(2, 2, requires_grad=True)

    def pack_hook(t):
        raise _checkpoint._StopRecomputationError("stop")

    with pytest.raises(_checkpoint._StopRecomputationError):
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t):
            fn_cls.apply(q, k, v, None, None, None, payload)

    assert ov.aot_calls == [("grad x", "fake_fwd", {})]
    assert ov.native_calls == []


def test_function_forward_counts_recompute_flag_from_payload_not_grad_mode():
    # torch.autograd.Function.forward always runs with grad mode disabled
    # internally (autograd's own no-grad guard), so torch.is_grad_enabled()
    # evaluated *inside* forward can never see the caller's real grad mode --
    # even with torch.enable_grad() active around the apply() call below, as
    # a genuine reentrant-checkpoint recompute would have. The recompute flag
    # must come from payload (computed by the caller before apply()), not be
    # recomputed here, or it is silently never set.
    ov = _FakeOverride()
    fn_cls = _sdpa_autograd_fn(torch)
    payload = _fake_fn_payload(ov, recompute=True)
    q = torch.randn(2, 2, requires_grad=True)
    k = torch.randn(2, 2, requires_grad=True)
    v = torch.randn(2, 2, requires_grad=True)

    with torch.enable_grad():
        fn_cls.apply(q, k, v, None, None, None, payload)

    assert ov.aot_calls == [("grad x", "fake_fwd", {"recompute": 1})]


def test_function_forward_execute_failure_counts_nothing_and_propagates():
    # Nothing ran, so nothing is counted here (note_aot is unreachable); the
    # caller (_call_grad) is the one that turns this into a native fallback.
    ov = _FailingExecuteOverride()
    fn_cls = _sdpa_autograd_fn(torch)
    payload = _fake_fn_payload(ov)
    q = torch.randn(2, 2, requires_grad=True)
    k = torch.randn(2, 2, requires_grad=True)
    v = torch.randn(2, 2, requires_grad=True)

    with pytest.raises(NotApplicable):
        fn_cls.apply(q, k, v, None, None, None, payload)

    assert ov.aot_calls == []
    assert ov.native_calls == []


_BSHD = (2, 4, 2, 8)  # [B, S, H, D] storage; attention sees its [B, H, S, D] view


def _bshd_qkv(packed):
    """q/k/v as BSHD-transposed views requiring grad: dense, or slices of one packed
    QKV buffer (rows 3x wider than D, so the declared strides have gaps)."""
    if packed:
        base = torch.randn(
            _BSHD[0], _BSHD[1], 3, _BSHD[2], _BSHD[3], requires_grad=True
        )
        return [base[:, :, i].transpose(1, 2) for i in range(3)]
    return [torch.randn(*_BSHD, requires_grad=True).transpose(1, 2) for _ in range(3)]


def _qkv_fn_payload(ov, q, k, v, bias=None):
    """``_fake_fn_payload`` with the layout fields ``_call_grad`` derives from real
    operands: the output's Q-order allocation and each operand's declared strides."""
    b, h, s, _ = q.shape
    alloc, inverse = _output_layout(tuple(q.shape), tuple(q.stride()), v.shape[-1])

    def layout(t):
        return _output_layout(tuple(t.shape), tuple(t.stride()), t.shape[-1])

    payload = _fake_fn_payload(ov)
    payload.update(
        alloc_dims=list(alloc),
        inverse=list(inverse),
        o_view_stride=_view_strides(alloc, inverse),
        stats_dims=(b, h, s, 1),
        dq_layout=layout(q),
        dk_layout=layout(k),
        dv_layout=layout(v),
        q_stride=tuple(q.stride()),
        k_stride=tuple(k.stride()),
        v_stride=tuple(v.stride()),
        bias_stride=tuple(bias.stride()) if bias is not None else None,
    )
    return payload


def _run_forward_backward(
    monkeypatch,
    ov,
    q,
    k,
    v,
    bias=None,
    relayout_saved=False,
    relayout_only=None,
    saved=None,
    dropout_p=0.0,
    pack_fn=None,
):
    """Forward through the real Function, then backward, with ``relayout_saved``
    optionally putting every saved tensor through a hook that returns a fresh
    contiguous copy (what ``save_on_cpu`` does); ``relayout_only`` narrows the hook
    to the saved tensors that are one of the given operands (same pointer, shape
    and strides) and saves every other tensor untouched. ``pack_fn``, if given, is
    the pack hook instead, whatever ``relayout_saved`` says. ``saved``, if given,
    collects every tensor the ``relayout_saved`` hook returns. ``dropout_p`` is the
    payload's (no seed/offset tensors are passed). Returns the tensors
    ``torch.empty_strided`` produced meanwhile, in call order."""
    created = []
    real_empty_strided = torch.empty_strided

    def spy(*args, **kwargs):
        t = real_empty_strided(*args, **kwargs)
        created.append(t)
        return t

    def is_selected(t):
        return relayout_only is None or any(
            t.data_ptr() == o.data_ptr()
            and t.shape == o.shape
            and t.stride() == o.stride()
            for o in relayout_only
        )

    def pack(t):
        packed = torch.empty(t.size()).copy_(t) if is_selected(t) else t
        if saved is not None:
            saved.append(packed)
        return packed

    monkeypatch.setattr(torch, "empty_strided", spy)
    fn_cls = _sdpa_autograd_fn(torch)
    payload = _qkv_fn_payload(ov, q, k, v, bias)
    payload["dropout_p"] = dropout_p
    if pack_fn is not None:
        hooks = torch.autograd.graph.saved_tensors_hooks(pack_fn, lambda t: t)
    elif relayout_saved:
        hooks = torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t)
    else:
        hooks = torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t)
    with hooks:
        o_dense = fn_cls.apply(q, k, v, bias, None, None, payload)
    o_dense.backward(torch.ones_like(o_dense))
    return created


@pytest.mark.parametrize("packed", [False, True], ids=["dense", "packed-slice"])
def test_function_backward_restrides_relaid_out_saved_qkv_before_launch(
    monkeypatch, packed
):
    # A saved-tensor hook re-lays q/k/v out (contiguous [B, H, S, D]) while the
    # backward graph still declares the forward-time strides. Dense declared
    # strides: the variant pack must point at fresh copies with exactly the
    # declared strides, never the relaid tensors. Gapped declared strides (slices
    # of a packed QKV buffer): no gapped copy is allocated; the relaid tensors,
    # already compact, launch against the contiguous backward graph.
    ov = _FakeOverride()
    q, k, v = _bshd_qkv(packed)
    declared = [tuple(t.stride()) for t in (q, k, v)]
    values = [t.detach().clone() for t in (q, k, v)]
    saved = []

    created = _run_forward_backward(
        monkeypatch, ov, q, k, v, relayout_saved=True, saved=saved
    )

    bwd_variant = ov.variants[-1]
    launched = [bwd_variant[uid] for uid in (_Q_UID, _K_UID, _V_UID)]
    if packed:
        assert created == []
        relaid = [
            next(t for t in saved if t.shape == value.shape and torch.equal(t, value))
            for value in values
        ]
        assert all(t.is_contiguous() for t in relaid)
        assert launched == [t.data_ptr() for t in relaid]
        assert [key[0] for key in ov.graph_keys] == ["bwd-contig"]
        assert ov.aot_calls[-1] == (
            "bwd x",
            "fake_bwd_contig",
            {"bwd_restride_contig": 1},
        )
        return
    assert [tuple(t.stride()) for t in created] == declared
    for copy, value in zip(created, values):
        assert torch.equal(copy, value)
    assert launched == [t.data_ptr() for t in created]
    assert ov.graph_keys == []
    assert ov.aot_calls[-1] == ("bwd x", "fake_bwd", {"bwd_restride": 1})


@pytest.mark.parametrize("dropout_p", [0.0, 0.1], ids=["p0", "dropout"])
@pytest.mark.parametrize("decline", ["build", "execute"])
def test_function_backward_declined_compact_graph_falls_back_to_gapped_copy(
    monkeypatch, caplog, decline, dropout_p
):
    # Packed-QKV slices relaid out by a saved-tensor hook take the compact
    # backward graph first. When that graph declines -- at build or at execute,
    # at any dropout_p -- the decline is logged at DEBUG with its reason, and the
    # saved operands are copied to their gapped declared strides and launched
    # against the forward-probed backward graph, counted aot with bwd_restride
    # and bwd_contig_declined. Nothing is recomputed natively (the payload
    # carries no native function, so a recompute would fail the test outright).
    caplog.set_level(logging.DEBUG, logger="hipdnn_torch")
    if decline == "build":
        ov = _FakeOverride(decline_build=True)
        reason = "check_support: declined"
    else:
        ov = _FakeOverride(fail_engines=("fake_bwd_contig",))
        reason = "execute: boom"
    q, k, v = _bshd_qkv(packed=True)
    declared = [tuple(t.stride()) for t in (q, k, v)]
    values = [t.detach().clone() for t in (q, k, v)]

    created = _run_forward_backward(
        monkeypatch, ov, q, k, v, relayout_saved=True, dropout_p=dropout_p
    )

    assert [key[0] for key in ov.graph_keys] == ["bwd-contig"]
    if decline == "build":
        assert ov.executed == ["fake_fwd", "fake_bwd"]
    else:
        assert ov.executed == ["fake_fwd", "fake_bwd_contig", "fake_bwd"]
    assert [tuple(t.stride()) for t in created] == declared
    for copy, value in zip(created, values):
        assert torch.equal(copy, value)
    bwd_variant = ov.variants[-1]
    assert [bwd_variant[uid] for uid in (_Q_UID, _K_UID, _V_UID)] == [
        t.data_ptr() for t in created
    ]
    extras = {"bwd_restride": 1, "bwd_contig_declined": 1}
    if dropout_p:
        extras["dropout"] = 1
    assert ov.aot_calls[-1] == ("bwd x", "fake_bwd", extras)
    assert ov.native_calls == []
    assert [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.DEBUG and reason in r.getMessage()
    ]


def test_function_backward_compact_graph_keeps_broadcast_bias_zero_strides(
    monkeypatch,
):
    # Packed-QKV slices force the compact backward graph; the relaid broadcast
    # mask ([1, 1, S, S] expanded over B and H) keeps stride 0 on those axes in
    # the compact graph's bias declaration, and is rebuilt from a [1, 1, S, S]
    # allocation expanded back (a stride-0 axis of extent > 1 cannot be written).
    ov = _FakeOverride()
    q, k, v = _bshd_qkv(packed=True)
    b, h, s, _ = q.shape
    bias = torch.randn(1, 1, s, s).expand(b, h, s, s)
    assert b > 1 and h > 1

    created = _run_forward_backward(monkeypatch, ov, q, k, v, bias, relayout_saved=True)

    assert [key[0] for key in ov.graph_keys] == ["bwd-contig"]
    assert ov.bwd_graph_calls[0]["bias_spec"] == (
        (b, h, s, s),
        (0, 0, s, 1),
        bias.dtype,
    )
    assert len(created) == 1  # only the bias: relaid q/k/v are already compact
    assert tuple(created[0].shape) == (1, 1, s, s)
    assert torch.equal(created[0].expand(b, h, s, s), bias)
    assert ov.variants[-1][_BIAS_UID] == created[0].data_ptr()
    assert ov.aot_calls[-1] == ("bwd x", "fake_bwd_contig", {"bwd_restride_contig": 1})


def test_function_backward_matching_saved_qkv_is_launched_uncopied(monkeypatch):
    ov = _FakeOverride()
    q, k, v = _bshd_qkv(packed=False)

    created = _run_forward_backward(monkeypatch, ov, q, k, v)

    assert created == []
    bwd_variant = ov.variants[-1]
    assert [bwd_variant[uid] for uid in (_Q_UID, _K_UID, _V_UID)] == [
        t.data_ptr() for t in (q, k, v)
    ]
    assert ov.aot_calls[-1] == ("bwd x", "fake_bwd", {})


@pytest.mark.parametrize("relayout_saved", [True, False], ids=["relaid", "as-saved"])
def test_function_backward_broadcast_bias_keeps_zero_strides(
    monkeypatch, relayout_saved
):
    # A relaid-out broadcast mask is rebuilt with its stride-0 axes (a stride-0
    # axis cannot be written); a mask saved untouched is not copied at all.
    ov = _FakeOverride()
    q, k, v = _bshd_qkv(packed=False)
    b, h, s, _ = q.shape
    bias = torch.randn(1, 1, s, s).expand(b, h, s, s)

    created = _run_forward_backward(
        monkeypatch, ov, q, k, v, bias, relayout_saved=relayout_saved
    )

    bwd_variant = ov.variants[-1]
    if relayout_saved:
        assert len(created) == 4  # q, k, v, bias
        assert tuple(created[3].expand(b, h, s, s).stride()) == (0, 0, s, 1)
        assert torch.equal(created[3].expand(b, h, s, s), bias)
        assert bwd_variant[_BIAS_UID] == created[3].data_ptr()
        assert ov.aot_calls[-1][2] == {"bwd_restride": 1}
    else:
        assert created == []
        assert bwd_variant[_BIAS_UID] == bias.data_ptr()
        assert ov.aot_calls[-1][2] == {}


def test_function_backward_restrides_gqa_saved_kv_to_their_own_strides(monkeypatch):
    # GQA (Hkv=2 < Hq=4) with V wider than Q/K (Dv=16): q, k and v each carry
    # different declared strides. After a relaying hook, each copy must take its
    # own operand's declared strides -- k never q's, v never q's or k's.
    ov = _FakeOverride()
    b, s, hq, hkv, d, dv = 2, 4, 4, 2, 8, 16
    q = torch.randn(b, s, hq, d, requires_grad=True).transpose(1, 2)
    k = torch.randn(b, s, hkv, d, requires_grad=True).transpose(1, 2)
    v = torch.randn(b, s, hkv, dv, requires_grad=True).transpose(1, 2)
    declared = [tuple(t.stride()) for t in (q, k, v)]
    assert len(set(declared)) == 3
    values = [t.detach().clone() for t in (q, k, v)]

    created = _run_forward_backward(monkeypatch, ov, q, k, v, relayout_saved=True)

    assert [tuple(t.stride()) for t in created] == declared
    for copy, value in zip(created, values):
        assert torch.equal(copy, value)
    bwd_variant = ov.variants[-1]
    assert [bwd_variant[uid] for uid in (_Q_UID, _K_UID, _V_UID)] == [
        t.data_ptr() for t in created
    ]
    assert ov.aot_calls[-1] == ("bwd x", "fake_bwd", {"bwd_restride": 1})


@pytest.mark.parametrize("which", [0, 1, 2], ids=["q", "k", "v"])
def test_function_backward_single_relaid_operand_sets_restride(monkeypatch, which):
    # A hook that relays out just one of q/k/v: only that operand is copied (to
    # its declared strides), the others launch as saved, and the bwd row still
    # carries bwd_restride=1 whichever operand it was.
    ov = _FakeOverride()
    qkv = _bshd_qkv(packed=False)
    target = qkv[which]
    declared = tuple(target.stride())

    created = _run_forward_backward(
        monkeypatch, ov, *qkv, relayout_saved=True, relayout_only=(target,)
    )

    assert len(created) == 1
    assert tuple(created[0].stride()) == declared
    assert torch.equal(created[0], target.detach())
    expected = [t.data_ptr() for t in qkv]
    expected[which] = created[0].data_ptr()
    bwd_variant = ov.variants[-1]
    assert [bwd_variant[uid] for uid in (_Q_UID, _K_UID, _V_UID)] == expected
    assert ov.aot_calls[-1] == ("bwd x", "fake_bwd", {"bwd_restride": 1})


def test_function_backward_relaid_bias_alone_sets_restride(monkeypatch):
    # q/k/v saved untouched, only the broadcast mask relaid: the mask copy alone
    # must still mark the bwd row bwd_restride=1.
    ov = _FakeOverride()
    q, k, v = _bshd_qkv(packed=False)
    b, h, s, _ = q.shape
    bias = torch.randn(1, 1, s, s).expand(b, h, s, s)

    created = _run_forward_backward(
        monkeypatch, ov, q, k, v, bias, relayout_saved=True, relayout_only=(bias,)
    )

    assert len(created) == 1
    assert tuple(created[0].expand(b, h, s, s).stride()) == (0, 0, s, 1)
    bwd_variant = ov.variants[-1]
    assert [bwd_variant[uid] for uid in (_Q_UID, _K_UID, _V_UID)] == [
        t.data_ptr() for t in (q, k, v)
    ]
    assert bwd_variant[_BIAS_UID] == created[0].data_ptr()
    assert ov.aot_calls[-1] == ("bwd x", "fake_bwd", {"bwd_restride": 1})


@pytest.mark.parametrize("which", [0, 1, 2], ids=["q", "k", "v"])
def test_function_backward_single_relaid_packed_operand_copies_all_compact(
    monkeypatch, which
):
    # One relaid slice of a packed QKV buffer is enough to take the compact
    # backward graph, which declares q, k and v all row-major: the relaid slice
    # launches as relaid, the two slices saved untouched (still gapped) are copied
    # compact, and the bwd row carries bwd_restride_contig.
    ov = _FakeOverride()
    qkv = _bshd_qkv(packed=True)
    target = qkv[which]
    untouched = [t for i, t in enumerate(qkv) if i != which]
    saved = []

    created = _run_forward_backward(
        monkeypatch, ov, *qkv, relayout_saved=True, relayout_only=(target,), saved=saved
    )

    relaid = next(
        t
        for t in saved
        if t.data_ptr() != target.data_ptr()
        and t.shape == target.shape
        and torch.equal(t, target.detach())
    )
    compact = _compact_strides(tuple(target.shape), tuple(target.stride()))
    assert [tuple(t.stride()) for t in created] == [compact, compact]
    for copy, t in zip(created, untouched):
        assert torch.equal(copy, t.detach())
    expected = [t.data_ptr() for t in created]
    expected.insert(which, relaid.data_ptr())
    bwd_variant = ov.variants[-1]
    assert [bwd_variant[uid] for uid in (_Q_UID, _K_UID, _V_UID)] == expected
    assert [key[0] for key in ov.graph_keys] == ["bwd-contig"]
    assert ov.aot_calls[-1] == ("bwd x", "fake_bwd_contig", {"bwd_restride_contig": 1})


def _bhsd_packed_qkv():
    """q/k/v of ``_bshd_qkv(packed=True)``'s shape, as slices of one packed
    [B, H, S, 3, D] buffer: gapped too, but in [B, H, S, D] memory order."""
    b, s, h, d = _BSHD
    base = torch.randn(b, h, s, 3, d, requires_grad=True)
    return [base[:, :, :, i] for i in range(3)]


@pytest.mark.parametrize("changed", ["qkv", "kv"])
def test_function_backward_compact_graph_key_follows_forward_layout(
    monkeypatch, changed
):
    # Packed slices in two forward layouts launch at the same compact strides,
    # but dQ/dK/dV take each operand's forward-time memory order, so each layout
    # needs its own compact graph and key -- also when only K and V change layout
    # (O and dQ follow Q, which keeps its layout).
    ov = _FakeOverride()
    first = _bshd_qkv(packed=True)
    other = _bhsd_packed_qkv()
    second = other if changed == "qkv" else [_bshd_qkv(packed=True)[0], *other[1:]]

    for qkv in (first, second):
        _run_forward_backward(monkeypatch, ov, *qkv, relayout_saved=True)

    assert [key[0] for key in ov.graph_keys] == ["bwd-contig"] * 2
    assert ov.graph_keys[0] != ov.graph_keys[1]
    launched = [
        tuple(call[name] for name in ("q_str", "k_str", "v_str"))
        for call in ov.bwd_graph_calls
    ]
    assert launched[0] == launched[1]
    for call, qkv in zip(ov.bwd_graph_calls, (first, second)):
        for name, t in zip(("dq_str", "dk_str", "dv_str"), qkv):
            layout = _output_layout(tuple(t.shape), tuple(t.stride()), t.shape[-1])
            assert call[name] == _view_strides(*layout)
    assert ov.bwd_graph_calls[0]["dk_str"] != ov.bwd_graph_calls[1]["dk_str"]


def _column_major(t):
    """A copy of ``t`` laid out column-major: strides grow from the first axis to
    the last."""
    axes = list(reversed(range(t.dim())))
    return torch.empty(tuple(reversed(t.shape)), dtype=t.dtype).permute(axes).copy_(t)


def _same_bits(a, b):
    """Whether float32 ``a`` and ``b`` hold the same bit patterns, NaNs included
    (O and the stats are never written by the stubbed execute)."""
    return torch.equal(
        a.contiguous().view(torch.int32), b.contiguous().view(torch.int32)
    )


@pytest.mark.parametrize("which", ["o", "stats"])
def test_function_backward_relaid_o_or_stats_alone_is_restrided(monkeypatch, which):
    # A hook that relays out only O, or only the stats, column-major: that tensor
    # alone is copied back to its dense allocation layout before launch, the
    # variant pack points at the copy, and the bwd row carries bwd_restride=1
    # while q/k/v launch as saved.
    ov = _FakeOverride()
    q, k, v = _bshd_qkv(packed=False)
    payload = _qkv_fn_payload(ov, q, k, v)
    dims, uid = {
        "o": (tuple(payload["alloc_dims"]), _O_UID),
        "stats": (tuple(payload["stats_dims"]), _STATS_UID),
    }[which]
    relaid = []

    def pack(t):
        if tuple(t.shape) != dims:
            return t
        relaid.append(_column_major(t))
        return relaid[-1]

    created = _run_forward_backward(monkeypatch, ov, q, k, v, pack_fn=pack)

    assert len(relaid) == 1
    assert tuple(relaid[0].stride()) != _contig_strides(dims)
    assert len(created) == 1
    assert tuple(created[0].stride()) == _contig_strides(dims)
    assert _same_bits(created[0], relaid[0])
    bwd_variant = ov.variants[-1]
    assert bwd_variant[uid] == created[0].data_ptr()
    assert [bwd_variant[u] for u in (_Q_UID, _K_UID, _V_UID)] == [
        t.data_ptr() for t in (q, k, v)
    ]
    assert ov.aot_calls[-1] == ("bwd x", "fake_bwd", {"bwd_restride": 1})


def test_function_backward_compact_graph_restrides_relaid_o(monkeypatch):
    # Packed-QKV slices relaid out row-major take the compact backward graph; a
    # column-major O relaid alongside them is still copied back to its dense
    # allocation layout, and the bwd row carries bwd_restride as well as
    # bwd_restride_contig.
    ov = _FakeOverride()
    q, k, v = _bshd_qkv(packed=True)
    o_dims = tuple(_qkv_fn_payload(ov, q, k, v)["alloc_dims"])
    assert o_dims != tuple(q.shape)
    relaid_o = []
    relaid_qkv = []

    def pack(t):
        if tuple(t.shape) == o_dims:
            relaid_o.append(_column_major(t))
            return relaid_o[-1]
        if t.shape == q.shape:
            relaid_qkv.append(torch.empty(t.size()).copy_(t))
            return relaid_qkv[-1]
        return t

    created = _run_forward_backward(monkeypatch, ov, q, k, v, pack_fn=pack)

    assert (len(relaid_o), len(relaid_qkv)) == (1, 3)
    assert len(created) == 1  # only O: the relaid q/k/v are already compact
    assert tuple(created[0].stride()) == _contig_strides(o_dims)
    assert _same_bits(created[0], relaid_o[0])
    bwd_variant = ov.variants[-1]
    assert bwd_variant[_O_UID] == created[0].data_ptr()
    assert [bwd_variant[u] for u in (_Q_UID, _K_UID, _V_UID)] == [
        t.data_ptr() for t in relaid_qkv
    ]
    assert [key[0] for key in ov.graph_keys] == ["bwd-contig"]
    assert ov.aot_calls[-1] == (
        "bwd x",
        "fake_bwd_contig",
        {"bwd_restride": 1, "bwd_restride_contig": 1},
    )


def _probing_grad_override():
    """A ``SdpaOverride`` whose ``_call_grad`` and backward run on CPU:
    ``_cached_graph`` records each key in ``graph_keys`` and calls ``build()``, the
    forward graph builder returns a placeholder, ``_bwd_graph`` records its
    arguments by name in ``bwd_graph_calls`` (:func:`_bwd_graph_args`), and
    ``_execute`` does nothing."""
    ov = SdpaOverride()
    ov.state = SimpleNamespace(
        torch=torch, lock=threading.Lock(), dtype_map={torch.float32: object()}
    )
    ov.graph_keys = []
    ov.bwd_graph_calls = []

    def cached_graph(key, build, describe, device):
        ov.graph_keys.append(key)
        build()
        return {"engine": f"fake {key[0]}"}

    def bwd_graph(*args, **kwargs):
        ov.bwd_graph_calls.append(_bwd_graph_args(*args, **kwargs))
        return SimpleNamespace()

    ov._cached_graph = cached_graph
    ov._fwd_stats_graph = lambda *args, **kwargs: SimpleNamespace()
    ov._bwd_graph = bwd_graph
    ov._execute = lambda entry, variant_pack, device: None
    return ov


def _relaid_copy(t):
    """What ``save_on_cpu`` hands back: a fresh row-major copy of ``t``."""
    return torch.empty(t.size(), dtype=t.dtype).copy_(t)


@pytest.mark.parametrize(
    "case",
    [
        {"is_causal": True},
        {"scale": 0.3},
        {"dropout_p": 0.1},
        {"mask": "bool"},
        {"mask": "float"},
    ],
    ids=["causal", "scale", "dropout", "bool-mask", "float-mask"],
)
def test_compact_bwd_graph_declares_what_the_forward_probed_graph_does(
    monkeypatch, case
):
    # A grad call on packed-QKV slices whose saved operands come back relaid out
    # row-major: the backward builds the compact graph, which must declare the
    # same scale, causal flag, dropout and bias as the backward graph _call_grad
    # probed at forward time -- O, dO, stats and dQ/dK/dV included -- and differ
    # only in the q/k/v/bias strides, each the compact strides of the declared
    # ones.
    ov = _probing_grad_override()
    gen = _FakeFallbackGenerator(seed=7, offset=100)
    monkeypatch.setattr(torch.cuda, "default_generators", {None: gen})
    q, k, v = _bshd_qkv(packed=True)
    b, h, s, d = q.shape
    is_causal = case.get("is_causal", False)
    scale = case.get("scale")
    dropout_p = case.get("dropout_p", 0.0)
    mask = {
        None: None,
        "bool": torch.rand(b, h, s, s) > 0.5,
        "float": torch.randn(b, h, s, s).transpose(-1, -2),
    }[case.get("mask")]
    native_calls = []

    with torch.autograd.graph.saved_tensors_hooks(_relaid_copy, lambda t: t):
        o = ov._call_grad(
            None,
            lambda: native_calls.append(True),
            q,
            k,
            v,
            mask,
            dropout_p,
            is_causal,
            scale,
            False,
            f"Sq={s},Skv={s},D={d},dtype=f32",
            "EFFICIENT",
            True,
        )
    assert native_calls == []
    o.backward(torch.ones_like(o))

    assert ov.fallback_reasons() == {}
    assert ov.bwd_totals() == (1, 0)
    assert [key[0] for key in ov.graph_keys] == ["fwd+stats", "bwd", "bwd-contig"]
    probed, compact = ov.bwd_graph_calls
    launch = ("q_str", "k_str", "v_str", "bias_spec")
    assert {n: a for n, a in compact.items() if n not in launch} == {
        n: a for n, a in probed.items() if n not in launch
    }
    eff_scale = scale if scale is not None else 1.0 / math.sqrt(d)
    assert (compact["scale"], compact["causal"], compact["dropout_p"]) == (
        eff_scale,
        is_causal,
        dropout_p,
    )
    for name, t in zip(launch, (q, k, v)):
        declared = tuple(t.stride())
        assert probed[name] == declared
        assert compact[name] == _compact_strides(tuple(t.shape), declared)
    if mask is None:
        assert probed["bias_spec"] is None
        assert compact["bias_spec"] is None
    else:
        shape, stride, dtype = probed["bias_spec"]
        assert (shape, dtype) == ((b, h, s, s), q.dtype)
        assert compact["bias_spec"] == (shape, _compact_strides(shape, stride), dtype)


# --------------------------------------------------------------------------- #
# _autocast_cast_needed: per-tensor cast-selection decision                   #
# --------------------------------------------------------------------------- #
def test_autocast_cast_needed_cuda_floating_not_target_needs_cast():
    assert (
        _autocast_cast_needed(
            is_cuda=True, is_floating=True, is_fp64=False, is_target_dtype=False
        )
        is True
    )


def test_autocast_cast_needed_already_target_untouched():
    assert (
        _autocast_cast_needed(
            is_cuda=True, is_floating=True, is_fp64=False, is_target_dtype=True
        )
        is False
    )


def test_autocast_cast_needed_fp64_untouched():
    assert (
        _autocast_cast_needed(
            is_cuda=True, is_floating=True, is_fp64=True, is_target_dtype=False
        )
        is False
    )


def test_autocast_cast_needed_non_floating_untouched():
    assert (
        _autocast_cast_needed(
            is_cuda=True, is_floating=False, is_fp64=False, is_target_dtype=False
        )
        is False
    )


def test_autocast_cast_needed_non_cuda_untouched():
    assert (
        _autocast_cast_needed(
            is_cuda=False, is_floating=True, is_fp64=False, is_target_dtype=False
        )
        is False
    )


# --------------------------------------------------------------------------- #
# SdpaOverride._autocast_cast: casting + version-tolerant lookups             #
# --------------------------------------------------------------------------- #
class _FakeDtype:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"<dtype {self.name}>"


_FP32 = _FakeDtype("fp32")
_BF16 = _FakeDtype("bf16")
_FP64 = _FakeDtype("fp64")
_BOOL = _FakeDtype("bool")


class _FakeAutocastTensor:
    """Minimal duck-typed tensor for ``_autocast_cast``: ``.dtype``,
    ``.is_cuda``, ``.is_floating_point()``, and a ``.to(dtype)`` that returns a
    NEW instance, so a cast is observable by identity."""

    def __init__(self, dtype, is_cuda=True, floating=True):
        self.dtype = dtype
        self.is_cuda = is_cuda
        self._floating = floating

    def is_floating_point(self):
        return self._floating

    def to(self, dtype):
        return _FakeAutocastTensor(dtype, is_cuda=self.is_cuda, floating=self._floating)


class _FakeTorchAutocast:
    """Modern (device-generic) autocast API stand-in."""

    float64 = _FP64

    def __init__(self, enabled=True, target=_BF16):
        self._enabled = enabled
        self._target = target

    def is_autocast_enabled(self, device_type=None):
        return self._enabled

    def get_autocast_dtype(self, device_type=None):
        return self._target


class _FakeTorchOldAutocastAPI:
    """Pre-device-generic autocast API stand-in: no ``device_type`` argument,
    and ``get_autocast_dtype`` does not exist at all (only the deprecated
    ``get_autocast_gpu_dtype``)."""

    float64 = _FP64

    def __init__(self, enabled=True, target=_BF16):
        self._enabled = enabled
        self._target = target

    def is_autocast_enabled(self):
        return self._enabled

    def get_autocast_gpu_dtype(self):
        return self._target


def test_autocast_cast_disabled_leaves_everything_untouched():
    ov = SdpaOverride()
    torch_stub = _FakeTorchAutocast(enabled=False)
    q = _FakeAutocastTensor(_FP32)
    k = _FakeAutocastTensor(_FP32)
    v = _FakeAutocastTensor(_BF16)
    mask = _FakeAutocastTensor(_FP32)
    out_q, out_k, out_v, out_mask = ov._autocast_cast(torch_stub, q, k, v, mask)
    assert out_q is q
    assert out_k is k
    assert out_v is v
    assert out_mask is mask


def test_autocast_cast_mixed_dtype_casts_only_what_needs_it():
    # fp32 q/k + bf16 v under bf16 autocast: only q/k cast (the mixed-dtype
    # case -- a cast decided from q alone would wrongly also touch v).
    ov = SdpaOverride()
    torch_stub = _FakeTorchAutocast(enabled=True, target=_BF16)
    q = _FakeAutocastTensor(_FP32)
    k = _FakeAutocastTensor(_FP32)
    v = _FakeAutocastTensor(_BF16)
    out_q, out_k, out_v, out_mask = ov._autocast_cast(torch_stub, q, k, v, None)
    assert out_q is not q and out_q.dtype is _BF16
    assert out_k is not k and out_k.dtype is _BF16
    assert out_v is v  # already the target dtype: untouched
    assert out_mask is None


def test_autocast_cast_fp64_untouched():
    ov = SdpaOverride()
    torch_stub = _FakeTorchAutocast(enabled=True, target=_BF16)
    q = _FakeAutocastTensor(_FP64)
    out_q, out_k, out_v, out_mask = ov._autocast_cast(torch_stub, q, None, None, None)
    assert out_q is q
    assert out_k is None
    assert out_v is None
    assert out_mask is None


def test_autocast_cast_bool_mask_untouched():
    ov = SdpaOverride()
    torch_stub = _FakeTorchAutocast(enabled=True, target=_BF16)
    q = _FakeAutocastTensor(_FP32)
    mask = _FakeAutocastTensor(_BOOL, floating=False)
    out_q, _out_k, _out_v, out_mask = ov._autocast_cast(torch_stub, q, None, None, mask)
    assert out_q is not q
    assert out_mask is mask


def test_autocast_cast_non_cuda_untouched():
    ov = SdpaOverride()
    torch_stub = _FakeTorchAutocast(enabled=True, target=_BF16)
    q = _FakeAutocastTensor(_FP32, is_cuda=False)
    out_q, _out_k, _out_v, _out_mask = ov._autocast_cast(
        torch_stub, q, None, None, None
    )
    assert out_q is q


def test_autocast_cast_version_tolerant_fallback_old_api():
    # Older torch: is_autocast_enabled()/get_autocast_gpu_dtype() take no
    # device argument at all; get_autocast_dtype does not exist.
    ov = SdpaOverride()
    torch_stub = _FakeTorchOldAutocastAPI(enabled=True, target=_BF16)
    q = _FakeAutocastTensor(_FP32)
    out_q, _out_k, _out_v, _out_mask = ov._autocast_cast(
        torch_stub, q, None, None, None
    )
    assert out_q.dtype is _BF16


def test_autocast_cast_missing_api_disables_entirely():
    class _NoAutocastTorch:
        float64 = _FP64

    ov = SdpaOverride()
    q = _FakeAutocastTensor(_FP32)
    out_q, _out_k, _out_v, _out_mask = ov._autocast_cast(
        _NoAutocastTorch(), q, None, None, None
    )
    assert out_q is q


# --------------------------------------------------------------------------- #
# _fwd_stats_graph / _bwd_graph: dropout seed/offset tensors must be rank 4   #
# --------------------------------------------------------------------------- #
class _FakeDescriptorDtype:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"<dtype {self.name}>"


_F16 = _FakeDescriptorDtype("f16")


class _FakeTensorBuilder:
    """Stands in for the frontend's ``Tensor`` builder: every ``set_*`` call
    mutates and returns ``self``, so the chain in ``sdpa.py``'s ``_declare`` helper
    works unchanged; the fully-configured object is what ``Graph.tensor``
    receives."""

    def __init__(self):
        self.name = None
        self.dims = None
        self.strides = None
        self.dtype = None
        self.uid = None
        self.output = False

    def set_name(self, name):
        self.name = name
        return self

    def set_dim(self, dims):
        self.dims = list(dims)
        return self

    def set_stride(self, strides):
        self.strides = list(strides)
        return self

    def set_data_type(self, dtype):
        self.dtype = dtype
        return self

    def set_uid(self, uid):
        self.uid = uid
        return self

    def set_output(self, flag):
        self.output = flag
        return self


class _FakeGraph:
    def __init__(self):
        self.tensors_by_uid = {}

    def set_io_data_type(self, dtype):
        pass

    def set_compute_data_type(self, dtype):
        pass

    def tensor(self, t):
        self.tensors_by_uid[t.uid] = t
        return t

    def sdpa(self, q, k, v, attrs):
        return _FakeTensorBuilder(), _FakeTensorBuilder()

    def sdpa_backward(self, q, k, v, o, do, stats, attrs):
        return _FakeTensorBuilder(), _FakeTensorBuilder(), _FakeTensorBuilder()


class _FakeSdpaAttributes:
    def set_attn_scale(self, scale):
        return self

    def set_causal_mask(self, causal):
        return self

    def set_generate_stats(self, flag):
        return self

    def set_dropout(self, p, seed_t, offset_t):
        self.dropout = (p, seed_t, offset_t)
        return self

    def set_bias(self, bias_t):
        return self


class _FakeSdpaBackwardAttributes(_FakeSdpaAttributes):
    pass


class _FakeDataType:
    FLOAT = "FLOAT"
    INT64 = "INT64"


class _FakeHipdnn:
    Graph = _FakeGraph
    Tensor = _FakeTensorBuilder
    SdpaAttributes = _FakeSdpaAttributes
    SdpaBackwardAttributes = _FakeSdpaBackwardAttributes
    DataType = _FakeDataType


def _graph_ov():
    ov = SdpaOverride()
    ov.state = SimpleNamespace(hipdnn=_FakeHipdnn(), dtype_map={_F16: "HALF"})
    return ov


def test_fwd_stats_graph_declares_seed_offset_rank4_int64():
    # Every FlyDSL forward matcher requires rank 4 (isServablePhiloxTensor);
    # the backend declines dropout entirely at rank 1.
    ov = _graph_ov()
    g = ov._fwd_stats_graph(
        [2, 8, 128, 64],
        [65536, 8192, 64, 1],
        _F16,
        [2, 8, 128, 64],
        [65536, 8192, 64, 1],
        _F16,
        [2, 8, 128, 64],
        [65536, 8192, 64, 1],
        _F16,
        [2, 8, 128, 64],
        [65536, 8192, 64, 1],
        _F16,
        [2, 8, 128, 1],
        [1024, 128, 1, 1],
        1.0,
        False,
        0.1,
        None,
    )
    seed_t = g.tensors_by_uid[_SEED_UID]
    offset_t = g.tensors_by_uid[_OFFSET_UID]
    assert seed_t.dims == [1, 1, 1, 1]
    assert seed_t.strides == [1, 1, 1, 1]
    assert seed_t.dtype == "INT64"
    assert offset_t.dims == [1, 1, 1, 1]
    assert offset_t.strides == [1, 1, 1, 1]
    assert offset_t.dtype == "INT64"


def test_bwd_graph_declares_seed_offset_rank4_int64():
    ov = _graph_ov()
    g = ov._bwd_graph(
        [2, 8, 128, 64],
        [65536, 8192, 64, 1],
        _F16,
        [2, 8, 128, 64],
        [65536, 8192, 64, 1],
        _F16,
        [2, 8, 128, 64],
        [65536, 8192, 64, 1],
        _F16,
        [2, 8, 128, 64],
        [65536, 8192, 64, 1],
        _F16,
        [2, 8, 128, 1],
        [1024, 128, 1, 1],
        [2, 8, 128, 64],
        [65536, 8192, 64, 1],
        [2, 8, 128, 64],
        [65536, 8192, 64, 1],
        [2, 8, 128, 64],
        [65536, 8192, 64, 1],
        1.0,
        False,
        0.1,
        None,
    )
    seed_t = g.tensors_by_uid[_SEED_UID]
    offset_t = g.tensors_by_uid[_OFFSET_UID]
    assert seed_t.dims == [1, 1, 1, 1]
    assert seed_t.strides == [1, 1, 1, 1]
    assert seed_t.dtype == "INT64"
    assert offset_t.dims == [1, 1, 1, 1]
    assert offset_t.strides == [1, 1, 1, 1]
    assert offset_t.dtype == "INT64"


# --------------------------------------------------------------------------- #
# SdpaOverride._call: an unreadable query shape falls back native, counted    #
# --------------------------------------------------------------------------- #
class _UnreadableShapeTensor(_FakeTensor):
    """A query whose ``.shape`` access raises ``error``."""

    def __init__(self, error):
        super().__init__(_QKV_SHAPE)
        self._error = error

    @property
    def shape(self):
        raise self._error


def _call_with_unreadable_shape(error):
    ov = SdpaOverride()
    ov.state = SimpleNamespace(torch=torch, lock=threading.Lock())
    native_calls = []

    def real(query, key, value, **kwargs):
        native_calls.append((query, key, value))
        return "native-result"

    q = _UnreadableShapeTensor(error)
    k = _FakeTensor(_QKV_SHAPE)
    v = _FakeTensor(_QKV_SHAPE)
    return ov, native_calls, (q, k, v), lambda: ov._call(real, q, k, v)


def test_call_unreadable_shape_goes_native_with_one_census_row():
    ov, native_calls, (q, k, v), run = _call_with_unreadable_shape(
        RuntimeError("no shape")
    )

    assert run() == "native-result"

    assert native_calls == [(q, k, v)]
    assert ov.totals() == (0, 1)
    assert ov.bwd_totals() == (0, 0)
    reasons = ov.fallback_reasons()
    assert sum(reasons.values()) == 1
    assert next(iter(reasons)).startswith("operand: shape unreadable")


def test_call_unreadable_shape_checkpoint_stop_propagates_uncounted():
    ov, native_calls, _, run = _call_with_unreadable_shape(
        _checkpoint._StopRecomputationError("stop")
    )

    with pytest.raises(_checkpoint._StopRecomputationError):
        run()

    assert native_calls == []
    assert ov.census() == {}
    assert ov.fallback_reasons() == {}


# --------------------------------------------------------------------------- #
# SdpaOverride._call: the inputs read for _grad_route reach it correctly       #
# --------------------------------------------------------------------------- #
class _FakeCudaTensor(_FakeTensor):
    """A duck-typed CUDA float32 operand: what ``_gate`` and ``_call`` read."""

    is_cuda = True
    dtype = torch.float32
    device = "cuda:0"


def _call_override():
    """A ``SdpaOverride`` over fake CUDA tensors whose ``_call_grad`` is stubbed,
    plus the list of arguments its native fallback was called with."""
    ov = SdpaOverride()
    ov.state = SimpleNamespace(
        torch=torch, lock=threading.Lock(), dtype_map={torch.float32: object()}
    )
    reached = []

    def stub(*args, **kwargs):
        reached.append(args)
        return "grad-sentinel"

    ov._call_grad = stub
    native_calls = []

    def real(query, key, value, **kwargs):
        native_calls.append(kwargs)
        return "native-result"

    return ov, real, native_calls, reached


def _cuda_qkv():
    return tuple(_FakeCudaTensor(_QKV_SHAPE, requires_grad=True) for _ in range(3))


def test_call_under_torch_compile_tracing_goes_native(monkeypatch):
    ov, real, native_calls, reached = _call_override()
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    q, k, v = _cuda_qkv()

    assert ov._call(real, q, k, v) == "native-result"

    assert reached == []
    assert len(native_calls) == 1
    assert ov.fallback_reasons() == {"compile: tracing": 1}


def test_call_deterministic_warn_only_still_routes_grad():
    ov, real, native_calls, reached = _call_override()
    q, k, v = _cuda_qkv()
    was_enabled = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        result = ov._call(real, q, k, v)
    finally:
        torch.use_deterministic_algorithms(was_enabled, warn_only=was_warn_only)

    assert result == "grad-sentinel"
    assert native_calls == []
    assert ov.fallback_reasons() == {}


def test_call_deterministic_strict_goes_native():
    ov, real, native_calls, reached = _call_override()
    q, k, v = _cuda_qkv()
    was_enabled = torch.are_deterministic_algorithms_enabled()
    was_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        result = ov._call(real, q, k, v)
    finally:
        torch.use_deterministic_algorithms(was_enabled, warn_only=was_warn_only)

    assert result == "native-result"
    assert reached == []
    assert ov.fallback_reasons() == {"grad: deterministic algorithms": 1}


def test_call_mask_requires_grad_is_read_from_the_original_mask():
    # The decision follows the caller's mask (not an autocast copy, whose
    # requires_grad a no_grad .to() drops), so a checkpoint's no-grad pass and its
    # recompute route alike.
    ov, real, native_calls, reached = _call_override()
    q, k, v = _cuda_qkv()
    mask = _FakeCudaTensor((128, 128), requires_grad=True)

    assert ov._call(real, q, k, v, attn_mask=mask) == "native-result"

    assert reached == []
    assert ov.fallback_reasons() == {"grad: attn_mask requires grad": 1}


# --------------------------------------------------------------------------- #
# SdpaOverride._call: every operand must be on the query's CUDA device         #
# --------------------------------------------------------------------------- #
def _off_device(shape, where):
    t = _FakeCudaTensor(shape)
    if where == "cpu":
        t.is_cuda = False
        t.device = "cpu"
    else:
        t.device = "cuda:1"
    return t


@pytest.mark.parametrize("where", ["cpu", "other-gpu"])
@pytest.mark.parametrize("name", ["key", "value", "attn_mask"])
def test_call_operand_off_query_device_goes_native(name, where):
    # A host or foreign-device pointer must never reach the kernel: the whole
    # call goes native with the caller's own arguments, so native PyTorch raises
    # its own device-mismatch error.
    ov, real, native_calls, reached = _call_override()
    q, k, v = _cuda_qkv()
    operands = {"key": k, "value": v, "attn_mask": None}
    shape = (128, 128) if name == "attn_mask" else _QKV_SHAPE
    operands[name] = _off_device(shape, where)

    result = ov._call(
        real, q, operands["key"], operands["value"], attn_mask=operands["attn_mask"]
    )

    assert result == "native-result"
    assert reached == []
    assert len(native_calls) == 1
    assert native_calls[0]["attn_mask"] is operands["attn_mask"]
    assert ov.fallback_reasons() == {f"{name} not on query device": 1}


def test_call_off_device_operands_checked_key_value_mask_in_order():
    ov, real, native_calls, reached = _call_override()
    q, k, _ = _cuda_qkv()
    v = _off_device(_QKV_SHAPE, "cpu")
    mask = _off_device((128, 128), "cpu")

    assert ov._call(real, q, k, v, attn_mask=mask) == "native-result"

    assert ov.fallback_reasons() == {"value not on query device": 1}


# --------------------------------------------------------------------------- #
# SdpaOverride._call: sdpa_kernel(MATH) keeps grad-eligible calls native       #
# --------------------------------------------------------------------------- #
_FUSED_FLAGS = ("flash_sdp_enabled", "mem_efficient_sdp_enabled", "cudnn_sdp_enabled")


def test_call_math_forced_grad_call_at_p0_goes_native(monkeypatch):
    # What `with sdpa_kernel(SDPBackend.MATH):` leaves set. At dropout_p == 0
    # nothing else consults the backend choice, so without this the call would
    # enter the once_differentiable Function and break create_graph=True.
    ov, real, native_calls, reached = _call_override()
    for flag in _FUSED_FLAGS:
        monkeypatch.setattr(torch.backends.cuda, flag, lambda: False)
    q, k, v = _cuda_qkv()

    assert ov._call(real, q, k, v) == "native-result"

    assert reached == []
    assert len(native_calls) == 1
    assert ov.fallback_reasons() == {"sdpa_kernel forces MATH": 1}
    assert all(key.startswith("grad ") for key in ov.census())


def test_call_fused_backend_enabled_still_routes_grad(monkeypatch):
    ov, real, native_calls, reached = _call_override()
    monkeypatch.setattr(torch.backends.cuda, "flash_sdp_enabled", lambda: True)
    monkeypatch.setattr(torch.backends.cuda, "mem_efficient_sdp_enabled", lambda: False)
    monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: False)
    q, k, v = _cuda_qkv()

    assert ov._call(real, q, k, v) == "grad-sentinel"

    assert native_calls == []
    assert ov.fallback_reasons() == {}


# --------------------------------------------------------------------------- #
# SdpaOverride._call: under autocast, a call declined without the cast        #
# operands makes no .to() copy                                               #
# --------------------------------------------------------------------------- #
class _CountingCudaTensor(_FakeCudaTensor):
    """A fake CUDA fp32 operand whose ``.to(dtype)`` is recorded in ``to_calls``
    and returns a fresh, contiguous, aligned copy in ``dtype``."""

    def __init__(self, shape, to_calls, requires_grad=False, stride=None):
        super().__init__(shape, stride=stride, requires_grad=requires_grad)
        self.to_calls = to_calls

    def to(self, dtype):
        self.to_calls.append(dtype)
        copy = _CountingCudaTensor(
            self.shape, self.to_calls, requires_grad=self.requires_grad
        )
        copy.dtype = dtype
        return copy


def _autocast_torch(compiling=False, deterministic=False, fused_enabled=True):
    """A ``torch`` stand-in with bf16 CUDA autocast on: everything ``_call`` reads
    before ``_call_plain`` / ``_call_grad``."""
    flag = lambda: fused_enabled  # noqa: E731
    return SimpleNamespace(
        float64=torch.float64,
        bool=torch.bool,
        is_autocast_enabled=lambda device_type=None: True,
        get_autocast_dtype=lambda device_type=None: torch.bfloat16,
        is_grad_enabled=lambda: True,
        are_deterministic_algorithms_enabled=lambda: deterministic,
        is_deterministic_algorithms_warn_only_enabled=lambda: False,
        cuda=SimpleNamespace(is_current_stream_capturing=lambda: False),
        compiler=SimpleNamespace(is_compiling=lambda: compiling),
        backends=SimpleNamespace(
            cuda=SimpleNamespace(
                flash_sdp_enabled=flag,
                mem_efficient_sdp_enabled=flag,
                cudnn_sdp_enabled=flag,
            )
        ),
        utils=torch.utils,
    )


def _autocast_call_override(fake_torch):
    ov, real, native_calls, reached = _call_override()
    ov.state.torch = fake_torch
    ov.state.dtype_map = {torch.float32: object(), torch.bfloat16: object()}
    to_calls = []
    qkv = tuple(
        _CountingCudaTensor(_QKV_SHAPE, to_calls, requires_grad=True) for _ in range(3)
    )
    return ov, real, native_calls, reached, to_calls, qkv


@pytest.mark.parametrize(
    "torch_kwargs, mask_requires_grad, reason",
    [
        ({"compiling": True}, False, "compile: tracing"),
        ({"deterministic": True}, False, "grad: deterministic algorithms"),
        ({}, True, "grad: attn_mask requires grad"),
        ({"fused_enabled": False}, False, "sdpa_kernel forces MATH"),
    ],
    ids=["compile", "deterministic", "mask-requires-grad", "math-forced"],
)
def test_call_host_only_decline_under_autocast_makes_no_cast(
    torch_kwargs, mask_requires_grad, reason
):
    ov, real, native_calls, reached, to_calls, (q, k, v) = _autocast_call_override(
        _autocast_torch(**torch_kwargs)
    )
    mask = _CountingCudaTensor((128, 128), to_calls, requires_grad=mask_requires_grad)

    assert ov._call(real, q, k, v, attn_mask=mask) == "native-result"

    assert to_calls == []
    assert reached == []
    assert native_calls[0]["attn_mask"] is mask
    assert ov.fallback_reasons() == {reason: 1}
    # The census key still carries the dtype autocast would have cast to.
    assert list(ov.census()) == ["grad Sq=128,Skv=128,D=64,dtype=bf16"]


def test_call_gate_decline_under_autocast_makes_no_cast():
    ov, real, native_calls, reached, to_calls, (q, k, _) = _autocast_call_override(
        _autocast_torch()
    )
    v = _off_device(_QKV_SHAPE, "other-gpu")

    assert ov._call(real, q, k, v) == "native-result"

    assert to_calls == []
    assert ov.fallback_reasons() == {"value not on query device": 1}
    assert list(ov.census()) == ["Sq=128,Skv=128,D=64,dtype=bf16"]


def test_call_served_grad_call_under_autocast_casts_each_operand_once():
    # The positive control: a call that is not declined casts Q/K/V once each and
    # hands the bf16 copies to _call_grad.
    ov, real, native_calls, reached, to_calls, (q, k, v) = _autocast_call_override(
        _autocast_torch()
    )

    assert ov._call(real, q, k, v) == "grad-sentinel"

    assert to_calls == [torch.bfloat16] * 3
    cast_q, cast_k, cast_v = reached[0][2:5]
    assert (cast_q.dtype, cast_k.dtype, cast_v.dtype) == (torch.bfloat16,) * 3
    assert native_calls == []


_BF16_SPEC = (_QKV_SHAPE, _contig_strides(_QKV_SHAPE), torch.bfloat16)
_O_STRIDE = _view_strides(*_output_layout(_QKV_SHAPE, _contig_strides(_QKV_SHAPE), 64))


def test_call_cached_plain_decline_under_autocast_makes_no_cast():
    ov, real, native_calls, reached, to_calls, _ = _autocast_call_override(
        _autocast_torch()
    )
    q, k, v = (_CountingCudaTensor(_QKV_SHAPE, to_calls) for _ in range(3))
    key = _plain_graph_key(
        _BF16_SPEC, _BF16_SPEC, _BF16_SPEC, _O_STRIDE, 0.125, False, None
    )
    ov._nope_cache[key] = "no engine applicable"

    assert ov._call(real, q, k, v) == "native-result"

    assert to_calls == []
    assert ov.fallback_reasons() == {"no engine applicable": 1}
    assert list(ov.census()) == ["Sq=128,Skv=128,D=64,dtype=bf16"]


def test_call_cached_grad_decline_under_autocast_makes_no_cast():
    ov, real, native_calls, reached, to_calls, (q, k, v) = _autocast_call_override(
        _autocast_torch()
    )
    fwd_key, bwd_key = _grad_graph_keys(
        _BF16_SPEC, _BF16_SPEC, _BF16_SPEC, _O_STRIDE, 0.125, False, 0.0, None
    )
    ov._graph_cache[fwd_key] = {"engine": "fake"}
    ov._nope_cache[bwd_key] = "check_support: no dbias"

    assert ov._call(real, q, k, v) == "native-result"

    assert to_calls == []
    assert reached == []
    assert ov.fallback_reasons() == {"grad: bwd: check_support: no dbias": 1}


def test_call_cached_bwd_decline_waits_for_the_forward_probe():
    # Only the backward key is cached as declined and the forward was never
    # built: _call_grad would probe the forward first, so nothing is decided
    # before the cast.
    ov, real, native_calls, reached, to_calls, (q, k, v) = _autocast_call_override(
        _autocast_torch()
    )
    _, bwd_key = _grad_graph_keys(
        _BF16_SPEC, _BF16_SPEC, _BF16_SPEC, _O_STRIDE, 0.125, False, 0.0, None
    )
    ov._nope_cache[bwd_key] = "check_support: no dbias"

    assert ov._call(real, q, k, v) == "grad-sentinel"

    assert to_calls == [torch.bfloat16] * 3


# --------------------------------------------------------------------------- #
# SdpaOverride._call_grad: a pack-hook failure after the forward executed      #
# --------------------------------------------------------------------------- #
def test_call_grad_pack_hook_failure_after_execute_propagates(monkeypatch):
    # save_on_cpu's pinned allocation can fail inside save_for_backward, after
    # the hipDNN forward ran, advanced the generator and was counted. The error
    # propagates as raised: no rewind, no native rerun, no native census row.
    ov = SdpaOverride()
    ov.state = SimpleNamespace(
        torch=torch, lock=threading.Lock(), dtype_map={torch.float32: object()}
    )
    ov._cached_graph = lambda key, build, describe, device: {"engine": "fake"}
    ov._execute = lambda entry, variant_pack, device: None
    gen = _FakeFallbackGenerator(seed=7, offset=100)
    monkeypatch.setattr(torch.cuda, "default_generators", {None: gen})
    native_calls = []

    def _native():
        native_calls.append(True)
        return "native-result"

    q, k, v = (torch.randn(1, 2, 4, 8, requires_grad=True) for _ in range(3))

    def pack_hook(t):
        raise RuntimeError("pinned memory allocation failed")

    with pytest.raises(RuntimeError, match="pinned memory allocation failed"):
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, lambda t: t):
            ov._call_grad(
                None,
                _native,
                q,
                k,
                v,
                None,
                0.1,
                False,
                None,
                False,
                "Sq=4,Skv=4,D=8,dtype=f32",
                "EFFICIENT",
                True,
            )

    assert native_calls == []
    assert gen.get_offset() == 100 + _dropout_advance("EFFICIENT", 1, 2, 4, 4)
    assert ov.totals() == (1, 0)
    assert ov.fallback_reasons() == {}


def test_call_grad_dropout_tensor_failure_rewinds_generator(monkeypatch):
    # The seed/offset allocation runs after the generator advanced. When it fails
    # (_dropout_tensors on a torch whose allocation raises), _call_grad rewinds
    # the generator, counts one native row naming the exception, and runs native.
    ov = SdpaOverride()
    ov.state = SimpleNamespace(
        torch=torch, lock=threading.Lock(), dtype_map={torch.float32: object()}
    )
    ov._cached_graph = lambda key, build, describe, device: {"engine": "fake"}
    ov._execute = lambda entry, variant_pack, device: None

    def dropout_tensors(torch_, seed, offset, device):
        return SdpaOverride._dropout_tensors(ov, _RaisingTorch, seed, offset, device)

    ov._dropout_tensors = dropout_tensors
    gen = _FakeFallbackGenerator(seed=7, offset=100)
    monkeypatch.setattr(torch.cuda, "default_generators", {None: gen})
    q, k, v = (torch.randn(1, 2, 4, 8, requires_grad=True) for _ in range(3))

    result = ov._call_grad(
        None,
        lambda: "native-result",
        q,
        k,
        v,
        None,
        0.1,
        False,
        None,
        False,
        "Sq=4,Skv=4,D=8,dtype=f32",
        "EFFICIENT",
        True,
    )

    assert result == "native-result"
    assert gen.get_offset() == 100
    assert ov.totals() == (0, 1)
    assert ov.fallback_reasons() == {"exception: RuntimeError: out of memory": 1}


def test_call_grad_payload_carries_each_operands_own_strides(monkeypatch):
    # GQA K and V in layouts of their own and a transposed float mask: the
    # Function receives the operands themselves, and the payload _call_grad
    # builds holds each operand's own declared strides and dQ/dK/dV layout --
    # never another operand's -- as does the backward graph it probes.
    ov = _probing_grad_override()
    applied = []

    class _RecordingFunction:
        @staticmethod
        def apply(*args):
            applied.append(args)
            return torch.empty(args[-1]["alloc_dims"])

    monkeypatch.setattr(
        "hipdnn_torch.sdpa._sdpa_autograd_fn", lambda torch_: _RecordingFunction
    )
    b, s, hq, hkv, d, dv = 2, 4, 4, 2, 8, 16
    q = torch.randn(b, s, hq, d, requires_grad=True).transpose(1, 2)
    k = torch.randn(b, hkv, s, d, requires_grad=True)
    v = torch.randn(b, s, hkv, dv, requires_grad=True).transpose(1, 2)
    mask = torch.randn(b, hq, s, s).transpose(-1, -2)
    strides = [tuple(t.stride()) for t in (q, k, v, mask)]
    assert len(set(strides)) == 4

    ov._call_grad(
        None,
        lambda: "native-result",
        q,
        k,
        v,
        mask,
        0.0,
        False,
        None,
        True,
        f"Sq={s},Skv={s},D={d},dtype=f32",
        None,
        True,
    )

    (args,) = applied
    query, key, value, bias, seed_t, offset_t, payload = args
    assert query is q and key is k and value is v and bias is mask
    assert (seed_t, offset_t) == (None, None)
    names = ("q_stride", "k_stride", "v_stride", "bias_stride")
    assert [payload[name] for name in names] == strides
    for name, t in zip(("dq_layout", "dk_layout", "dv_layout"), (q, k, v)):
        layout = _output_layout(tuple(t.shape), tuple(t.stride()), t.shape[-1])
        assert _as_tuples(payload[name]) == _as_tuples(layout)
    assert payload["enable_gqa"] is True
    (probed,) = ov.bwd_graph_calls
    assert [probed[name] for name in ("q_str", "k_str", "v_str")] == strides[:3]
    assert probed["bias_spec"] == ((b, hq, s, s), strides[3], mask.dtype)


# --------------------------------------------------------------------------- #
# SdpaOverride._call: the operand stage reads the autocast copies              #
# --------------------------------------------------------------------------- #
def test_call_unaligned_operand_with_aligned_autocast_copy_reaches_call_grad():
    # An fp32 query at a pointer that is not 16-byte aligned is served under
    # autocast: the operand stage checks the bf16 copy the graphs will see, a
    # fresh aligned allocation, not the caller's operand.
    ov, real, native_calls, reached, to_calls, (q, k, v) = _autocast_call_override(
        _autocast_torch()
    )
    q._ptr = 17

    assert ov._call(real, q, k, v) == "grad-sentinel"

    assert native_calls == []
    assert ov.fallback_reasons() == {}
    cast_q = reached[0][2]
    assert (cast_q.dtype, cast_q.data_ptr()) == (torch.bfloat16, 16)


def test_call_dropout_sdp_choice_sees_the_autocast_copies():
    # At dropout_p > 0 native's backend choice is asked about the operands the
    # graphs will see: the bf16 copies, not the caller's fp32 operands.
    ov, real, native_calls, reached, to_calls, (q, k, v) = _autocast_call_override(
        _autocast_torch()
    )
    seen = []

    def sdp_choice(torch_, query, key, value, *rest):
        seen.append((query.dtype, key.dtype, value.dtype))
        return "EFFICIENT"

    ov._sdp_choice = sdp_choice

    assert ov._call(real, q, k, v, dropout_p=0.1) == "grad-sentinel"

    assert seen == [(torch.bfloat16,) * 3]
    assert to_calls == [torch.bfloat16] * 3
    assert native_calls == []


# --------------------------------------------------------------------------- #
# _cached_decline: predicts the key a declined call recorded                  #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "shape, stride",
    [
        ((2, 2, 4, 8), (64, 32, 8, 1)),
        ((2, 2, 4, 8), (64, 8, 16, 1)),
        ((2, 2, 4, 8), (1, 2, 4, 16)),
        ((1, 2, 4, 8), (0, 32, 8, 1)),
        ((1, 2, 4, 8), (999, 32, 8, 1)),
    ],
    ids=["contiguous", "bshd-view", "column-major", "size1-stride0", "size1-any"],
)
def test_cast_copy_keeps_the_strides_dense_non_overlapping_accepts(shape, stride):
    # _cached_decline predicts a cast copy's strides as the uncast operand's for
    # exactly the layouts _dense_non_overlapping accepts: Tensor.to(dtype) keeps
    # them.
    t = torch.empty_strided(shape, stride)

    assert _dense_non_overlapping(shape, stride) is True
    assert tuple(t.to(torch.bfloat16).stride()) == stride


def test_cast_copy_of_a_gapped_operand_changes_its_strides():
    # The layouts _dense_non_overlapping rejects are the ones .to(dtype) does not
    # keep, so _cached_decline leaves them to be decided after the cast.
    t = torch.empty(2, 4, 3, 2, 8)[:, :, 0].transpose(1, 2)

    assert _dense_non_overlapping(tuple(t.shape), tuple(t.stride())) is False
    assert tuple(t.to(torch.bfloat16).stride()) != tuple(t.stride())


def _declining_override(stage):
    """A ``SdpaOverride`` running the real ``_cached_graph`` on CPU whose graph
    builders all decline, so the key ``_call_plain`` / ``_call_grad`` builds is
    remembered as declined. ``stage == "bwd"`` serves the forward+stats graph
    from the cache, so the backward graph is the one declined."""
    ov = SdpaOverride()
    ov.state = SimpleNamespace(torch=torch, lock=threading.Lock())
    ov._bind_stream = lambda device: None

    def decline(*args, **kwargs):
        raise NotApplicable("check_support: declined")

    ov._graph = ov._fwd_stats_graph = ov._bwd_graph = decline
    if stage == "bwd":
        cached_graph = ov._cached_graph

        def serve_forward(key, build, describe, device):
            if key[0] == "fwd+stats":
                ov._graph_cache[key] = {"engine": "fake"}
            return cached_graph(key, build, describe, device)

        ov._cached_graph = serve_forward
    return ov


def _decline_operands(case):
    """``(uncast, cast, is_causal, scale)`` of one cached-decline ``case`` under
    bf16 autocast: ``uncast`` is the caller's fp32 (query, key, value,
    attn_mask), ``cast`` the operands the graphs are built from. The query is a
    permuted (BSHD) view. In ``"non-dense"`` the query is a packed-QKV slice,
    whose ``.to()`` copy does not keep its gapped strides; its graphs are built
    from a bf16 slice with those very gapped strides, the key a prediction that
    kept them would find."""
    b, s, h, d = _BSHD
    q = torch.randn(b, s, h, d).transpose(1, 2)
    k = torch.randn(b, h, s, d)
    v = torch.randn(b, h, s, d)
    mask = None
    if case == "bool-mask":
        mask = (torch.rand(b, h, s, s) > 0.5).transpose(-1, -2)
    elif case == "float-mask":
        mask = torch.randn(b, h, s, s).transpose(-1, -2)
    uncast = (q, k, v, mask)
    cast = tuple(
        t.to(torch.bfloat16) if t is not None and t.is_floating_point() else t
        for t in uncast
    )
    if case == "non-dense":
        packed = torch.randn(b, s, 3, h, d)
        uncast = (packed[:, :, 0].transpose(1, 2), *uncast[1:])
        cast_q = packed.to(torch.bfloat16)[:, :, 0].transpose(1, 2)
        assert cast_q.stride() == uncast[0].stride()
        cast = (cast_q, *cast[1:])
    return uncast, cast, case == "causal", 0.3 if case == "scale" else None


@pytest.mark.parametrize("stage", ["plain", "fwd", "bwd"])
@pytest.mark.parametrize(
    "case", ["bool-mask", "float-mask", "causal", "scale", "non-dense"]
)
def test_cached_decline_finds_the_key_a_declined_call_recorded(stage, case):
    # A call whose graph declines records its key. _cached_decline, predicting
    # that key from the caller's uncast operands before any autocast copy, must
    # find it through _known_decline and return the reason the call was counted
    # with. A non-dense cast operand is never predicted: its copy's strides are
    # not known before casting.
    uncast, cast, is_causal, scale = _decline_operands(case)
    ov = _declining_override(stage)

    def native():
        return "native-result"

    if stage == "plain":
        result = ov._call_plain(native, *cast, is_causal, scale, "base")
    else:
        result = ov._call_grad(
            None, native, *cast, 0.0, is_causal, scale, False, "base", None, True
        )

    assert result == "native-result"
    (reason,) = ov.fallback_reasons()
    (declined,) = ov._nope_cache
    assert ov._known_decline(declined) == "check_support: declined"
    assert reason.endswith("check_support: declined")

    asked = []
    known_decline = ov._known_decline

    def spy(key):
        asked.append(key)
        return known_decline(key)

    ov._known_decline = spy
    cast_flags = tuple(t is not None and t.is_floating_point() for t in uncast)
    found = _cached_decline(
        ov,
        "plain" if stage == "plain" else "grad",
        uncast,
        cast_flags,
        torch.bfloat16,
        torch.bool,
        0.0,
        is_causal,
        scale,
    )

    if case == "non-dense":
        assert found is None
        assert asked == []
    else:
        assert found == reason
        assert declined in asked
