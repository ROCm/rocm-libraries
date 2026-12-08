# Copyright © Advanced Micro Devices, Inc., or its affiliates.
# SPDX-License-Identifier:  MIT

"""Pure-CPU, provider-free tests for native-routing + the translation helpers.

Under the pure-passthrough contract the overrides make **no** capability or
correctness pre-judgement: they build the graph from the tensor's actual dims +
strides at true rank and let hipDNN decide. So a ``_gate`` has only the two
legitimate stops that keep the FFI safe -- a non-CUDA tensor (``execute()`` needs a
device pointer) and a dtype with no ``DataType`` enum (nothing to ``set_data_type``).
SDPA's gate also sends a key, value or mask that is not on the query's CUDA device
native. Every op except SDPA has a third stop, ``_grad_stop``: with grad enabled and
an operand that requires grad, the call goes native, since no backward is built.
These tests pin those native-routing conditions, plus the *pure
translation helpers* (``_ntuple`` / ``_resolve_pads`` padding math, the
``[1,…,1,*ns]`` scale-view builder, the N-D matmul operand builder, and the
gelu/silu ``_mode`` map) -- with fake tensors and a fake ``state``, so they run in CI
on any box (no bootstrap, no GPU, no provider ``.so``).
"""

import os
import threading
from types import SimpleNamespace

import pytest

from hipdnn_torch.activation import GeluOverride, SiluOverride
from hipdnn_torch.bootstrap import BootstrapError, _torch_backend_path
from hipdnn_torch.conv import Conv2dFpropOverride, _ntuple, _resolve_pads
from hipdnn_torch.layernorm import LayerNormOverride
from hipdnn_torch.linear import LinearOverride
from hipdnn_torch.rmsnorm import RmsNormOverride, _scale_view
from hipdnn_torch.sdpa import SdpaOverride, _output_layout


class _FakeDtype:
    """A stand-in for a ``torch.dtype`` -- a unique, hashable sentinel with a repr."""

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"<dtype {self.name}>"


# F16/BF16/F32 are all graph-mappable (present in state.dtype_map); INT8 stands in
# for a dtype the graph builder cannot map, so the dtype stop declines it.
F16 = _FakeDtype("f16")
BF16 = _FakeDtype("bf16")
F32 = _FakeDtype("f32")
INT8 = _FakeDtype("int8")  # not in dtype_map -> "not graph-mappable"


def _contig_strides(shape):
    strides = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        strides[i] = strides[i + 1] * shape[i + 1]
    return tuple(strides)


class _FakeTensor:
    """Minimal tensor: just the attributes the gates + helpers read."""

    def __init__(
        self,
        shape,
        dtype=F16,
        is_cuda=True,
        stride=None,
        requires_grad=False,
        device=None,
    ):
        self._shape = tuple(shape)
        self.dtype = dtype
        self.is_cuda = is_cuda
        self.device = device or ("cuda:0" if is_cuda else "cpu")
        self._stride = tuple(stride) if stride is not None else _contig_strides(shape)
        self.requires_grad = requires_grad

    @property
    def shape(self):
        return self._shape

    def dim(self):
        return len(self._shape)

    def numel(self):
        n = 1
        for d in self._shape:
            n *= d
        return n

    def stride(self, i=None):
        return self._stride if i is None else self._stride[i]


def _fake_torch(grad_enabled=True):
    return SimpleNamespace(
        float16=F16,
        bfloat16=BF16,
        float32=F32,
        is_grad_enabled=lambda: grad_enabled,
    )


def _make(cls, grad_enabled=True):
    """Construct an override with just enough fake ``state`` for the gate/helpers.
    ``dtype_map`` mirrors bootstrap's (f16/bf16/f32 are graph-mappable); only
    membership is checked by the gate. ``grad_enabled`` feeds the fake
    ``torch.is_grad_enabled()`` that ``_grad_stop`` reads."""
    ov = cls()
    ov.state = SimpleNamespace(
        torch=_fake_torch(grad_enabled),
        dtype_map={F16: "HALF", BF16: "BFLOAT16", F32: "FLOAT"},
        lock=threading.Lock(),
    )
    return ov


# Each override's gate and the argument it inspects (all reduce to the input/query;
# SDPA's key/value are the query itself, so only the query's own stops are under
# test here).
_GATED = [
    (LinearOverride, lambda ov, t: ov._gate(t)),
    (RmsNormOverride, lambda ov, t: ov._gate(t)),
    (LayerNormOverride, lambda ov, t: ov._gate(t)),
    (SdpaOverride, lambda ov, t: ov._gate(t, t, t, None, t.dtype)),
    (SiluOverride, lambda ov, t: ov._gate(t)),
    (GeluOverride, lambda ov, t: ov._gate(t)),
    (Conv2dFpropOverride, lambda ov, t: ov._gate(t, t)),
]


# --------------------------------------------------------------------------- #
# The native-routing stops, for every override                                #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("cls, call", _GATED)
@pytest.mark.parametrize("dt", [F16, BF16, F32])
def test_gate_accepts_mappable_dtype_on_cuda(cls, call, dt):
    # f32 is graph-mappable now too: no dtype pre-filter beyond "has a DataType".
    ov = _make(cls)
    ok, reason = call(ov, _FakeTensor((8, 128, 4, 4), dt))
    assert ok, reason


@pytest.mark.parametrize("cls, call", _GATED)
def test_gate_routes_non_cuda_to_native(cls, call):
    ov = _make(cls)
    ok, reason = call(ov, _FakeTensor((8, 128, 4, 4), F16, is_cuda=False))
    assert not ok
    assert "cuda" in reason


@pytest.mark.parametrize("cls, call", _GATED)
def test_gate_routes_unmappable_dtype_to_native(cls, call):
    ov = _make(cls)
    ok, reason = call(ov, _FakeTensor((8, 128, 4, 4), INT8))
    assert not ok
    assert "not graph-mappable" in reason


# --------------------------------------------------------------------------- #
# non-SDPA ops decline under grad so autograd keeps a real grad_fn           #
# --------------------------------------------------------------------------- #
_AUTOGRAD_REASON = "autograd: grad enabled and operand requires grad (no backward)"


class _GradStopProbe(BaseException):
    """Raised by the ``_grad_stop`` spy in :func:`_grad_stop_reason` to cut
    ``_call()`` short right after the real ``_grad_stop`` runs, carrying its
    reason (or ``None``). A ``BaseException`` (not ``Exception``) so it is
    never swallowed by a ``_call``'s own ``except Exception`` fallback
    handler -- the "did not stop" branch needs no further fake graph-build
    state (dtype_map's ``finfo``, a handle, a lock, ...) past this point."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def _grad_stop_reason(case, *args, **kwargs):
    """Build ``case(*args, **kwargs)`` -> ``(ov, invoke)`` and drive
    ``invoke(native)`` (which calls ``ov._call(...)``), spying on
    ``ov._grad_stop`` so the real check runs against the real operands the
    call site passes it, then raises to stop right there. Returns the reason
    the real ``_grad_stop`` returned (or ``None``); asserts the call site
    actually reaches it."""
    ov, invoke = case(*args, **kwargs)
    real_grad_stop = ov._grad_stop

    def _spy(*tensors):
        raise _GradStopProbe(real_grad_stop(*tensors))

    ov._grad_stop = _spy
    try:
        invoke(lambda *a, **k: "native")
    except _GradStopProbe as probe:
        return probe.reason
    raise AssertionError("ov._call() never reached _grad_stop")


# Each case builds an override plus ``invoke(native)``, which calls its
# ``_call`` with fake operands. Operands that a case lacks (rmsnorm has no
# bias, activations have neither weight nor bias) ignore the matching flag.
def _linear_case(grad_enabled, input_rg=False, weight_rg=False, bias_rg=False):
    ov = _make(LinearOverride, grad_enabled)
    input = _FakeTensor((4, 8), requires_grad=input_rg)
    weight = _FakeTensor((16, 8), requires_grad=weight_rg)
    bias = _FakeTensor((16,), requires_grad=bias_rg)
    return ov, lambda native: ov._call(native, input, weight, bias)


def _conv_case(grad_enabled, input_rg=False, weight_rg=False, bias_rg=False):
    ov = _make(Conv2dFpropOverride, grad_enabled)
    input = _FakeTensor((1, 4, 8, 8), requires_grad=input_rg)
    weight = _FakeTensor((4, 4, 3, 3), requires_grad=weight_rg)
    bias = _FakeTensor((4,), requires_grad=bias_rg)
    return ov, lambda native: ov._call(native, input, weight, bias)


def _layernorm_case(grad_enabled, input_rg=False, weight_rg=False, bias_rg=False):
    ov = _make(LayerNormOverride, grad_enabled)
    input = _FakeTensor((4, 8), requires_grad=input_rg)
    weight = _FakeTensor((8,), requires_grad=weight_rg)
    bias = _FakeTensor((8,), requires_grad=bias_rg)
    return ov, lambda native: ov._call(native, input, (8,), weight, bias)


def _rmsnorm_case(grad_enabled, input_rg=False, weight_rg=False, bias_rg=False):
    ov = _make(RmsNormOverride, grad_enabled)
    input = _FakeTensor((4, 8), requires_grad=input_rg)
    weight = _FakeTensor((8,), requires_grad=weight_rg)
    return ov, lambda native: ov._call(native, input, (8,), weight)


def _silu_case(grad_enabled, input_rg=False, weight_rg=False, bias_rg=False):
    ov = _make(SiluOverride, grad_enabled)
    input = _FakeTensor((4, 8), requires_grad=input_rg)
    return ov, lambda native: ov._call(native, input)


def _gelu_case(grad_enabled, input_rg=False, weight_rg=False, bias_rg=False):
    ov = _make(GeluOverride, grad_enabled)
    input = _FakeTensor((4, 8), requires_grad=input_rg)
    return ov, lambda native: ov._call(native, input)


# (name, case, takes_weight, takes_bias) -- the "only weight / only bias
# requires grad" cases below run over the ops that take that operand.
_GRAD_STOP_OPS = [
    ("linear", _linear_case, True, True),
    ("conv2d", _conv_case, True, True),
    ("layer_norm", _layernorm_case, True, True),
    ("rms_norm", _rmsnorm_case, True, False),
    ("silu", _silu_case, False, False),
    ("gelu", _gelu_case, False, False),
]

_ALL_OPS = [(n, c) for n, c, _, _ in _GRAD_STOP_OPS]

# One parameter per (op, operand that alone requires grad).
_STOP_OPERANDS = [
    pytest.param(case, {f"{operand}_rg": True}, id=f"{name}-{operand}")
    for name, case, takes_weight, takes_bias in _GRAD_STOP_OPS
    for operand, takes in (
        ("input", True),
        ("weight", takes_weight),
        ("bias", takes_bias),
    )
    if takes
]


@pytest.mark.parametrize("case, requires_grad", _STOP_OPERANDS)
def test_grad_stop_fires_when_the_operand_requires_grad(case, requires_grad):
    assert _grad_stop_reason(case, True, **requires_grad) == _AUTOGRAD_REASON


@pytest.mark.parametrize("name, case", _ALL_OPS)
def test_grad_stop_passes_when_grad_disabled(name, case):
    assert _grad_stop_reason(case, False, True, True, True) is None


@pytest.mark.parametrize("name, case", _ALL_OPS)
def test_grad_stop_passes_when_nothing_requires_grad(name, case):
    assert _grad_stop_reason(case, True) is None


@pytest.mark.parametrize("case, requires_grad", _STOP_OPERANDS)
def test_call_routes_native_when_the_operand_requires_grad(case, requires_grad):
    """No spy: the real ``_call`` path with grad enabled. The stop must turn
    the call into one native call, counted as native with the autograd
    reason -- the ``if reason:`` branch after ``_grad_stop`` is what is
    under test, not ``_grad_stop`` alone."""
    ov, invoke = case(True, **requires_grad)
    native_calls = []

    def native(*args, **kwargs):
        native_calls.append((args, kwargs))
        return "native-result"

    assert invoke(native) == "native-result"
    assert len(native_calls) == 1
    assert ov.totals() == (0, 1)
    assert ov.fallback_reasons() == {_AUTOGRAD_REASON: 1}


def test_sdpa_gate_path_ignores_requires_grad():
    # SDPA has no _grad_stop call in its path: its only pre-routing stop
    # is _gate, which must keep passing a requires_grad input through, unlike
    # the six ops above whose _call stops on it via _grad_stop.
    ov = _make(SdpaOverride)
    t = _FakeTensor((2, 8, 128, 64), requires_grad=True)
    ok, reason = ov._gate(t, t, t, None, t.dtype)
    assert ok, reason


@pytest.mark.parametrize(
    "is_cuda, device", [(False, "cpu"), (True, "cuda:1")], ids=["cpu", "other-gpu"]
)
@pytest.mark.parametrize("name", ["key", "value", "attn_mask"])
def test_sdpa_gate_routes_operand_off_query_device_to_native(name, is_cuda, device):
    # Each of key, value and a mask must sit on the query's CUDA device: a host or
    # foreign-device pointer would otherwise reach the kernel.
    ov = _make(SdpaOverride)
    q = _FakeTensor((2, 8, 128, 64))
    operands = {"key": q, "value": q, "attn_mask": _FakeTensor((128, 128))}
    operands[name] = _FakeTensor((2, 8, 128, 64), is_cuda=is_cuda, device=device)
    ok, reason = ov._gate(
        q, operands["key"], operands["value"], operands["attn_mask"], q.dtype
    )
    assert not ok
    assert reason == f"{name} not on query device"


def test_sdpa_gate_accepts_operands_on_query_device_and_no_mask():
    ov = _make(SdpaOverride)
    q = _FakeTensor((2, 8, 128, 64), device="cuda:1")
    kv = _FakeTensor((2, 8, 128, 64), device="cuda:1")
    ok, reason = ov._gate(q, kv, kv, None, q.dtype)
    assert ok, reason


def test_sdpa_gate_reads_the_post_autocast_query_dtype():
    # Under autocast the query's own dtype is not the one the graph is built in:
    # the gate takes the post-cast dtype from the caller.
    ov = _make(SdpaOverride)
    q = _FakeTensor((2, 8, 128, 64), dtype=INT8)
    ok, reason = ov._gate(q, q, q, None, BF16)
    assert ok, reason


# --------------------------------------------------------------------------- #
# conv._ntuple helper (rank-generic; n=2 for conv2d)                           #
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "value, expected",
    [
        (1, (1, 1)),
        (2, (2, 2)),
        ((3, 4), (3, 4)),
        ([5, 6], (5, 6)),
        ((7,), (7, 7)),  # single-element sequence broadcasts
        ("same", None),  # padding strings are not an n-tuple
        ("valid", None),
        ((1, 2, 3), None),  # rank-3 is not a 2D conv hyperparam
    ],
)
def test_ntuple_normalisation(value, expected):
    assert _ntuple(value, 2) == expected


# --------------------------------------------------------------------------- #
# conv._resolve_pads translation ('valid'/'same'/numeric)                      #
# --------------------------------------------------------------------------- #
def test_resolve_pads_valid_is_zero():
    assert _resolve_pads("valid", (1, 1), (3, 3), 2) == ((0, 0), (0, 0))


def test_resolve_pads_same_odd_kernel_symmetric():
    # total = dil*(k-1) = 2; pre = 1, post = 1.
    assert _resolve_pads("same", (1, 1), (3, 3), 2) == ((1, 1), (1, 1))


def test_resolve_pads_same_even_kernel_trailing_heavy():
    # total = dil*(k-1) = 3; pre = 1, post = 2 (torch pads the trailing side more).
    assert _resolve_pads("same", (1, 1), (4, 4), 2) == ((1, 1), (2, 2))


def test_resolve_pads_same_dilated():
    # dil=2, k=3 -> total = 2*2 = 4; pre = 2, post = 2.
    assert _resolve_pads("same", (2, 2), (3, 3), 2) == ((2, 2), (2, 2))


def test_resolve_pads_numeric_is_symmetric():
    assert _resolve_pads((2, 3), (1, 1), (3, 3), 2) == ((2, 3), (2, 3))
    assert _resolve_pads(1, (1, 1), (3, 3), 2) == ((1, 1), (1, 1))


def test_resolve_pads_unknown_string_declines():
    assert _resolve_pads("wrap", (1, 1), (3, 3), 2) is None


# --------------------------------------------------------------------------- #
# rmsnorm._scale_view -- [1,...,1,*param.shape] rank-expanding view            #
# --------------------------------------------------------------------------- #
def test_scale_view_expands_leading_unit_dims():
    param = _FakeTensor((128,), F16)  # contiguous [128], stride (1,)
    dims, strides = _scale_view(param, 3)
    assert dims == [1, 1, 128]
    assert strides == [0, 0, 1]  # leading batch dims strided 0 (pure description)


def test_scale_view_multi_axis_normalized_shape():
    param = _FakeTensor((16, 32), F16)  # stride (32, 1)
    dims, strides = _scale_view(param, 4)
    assert dims == [1, 1, 16, 32]
    assert strides == [0, 0, 32, 1]


def test_scale_view_same_rank_is_identity_shape():
    param = _FakeTensor((8, 128), F16)
    dims, strides = _scale_view(param, 2)
    assert dims == [8, 128]
    assert strides == [128, 1]


# --------------------------------------------------------------------------- #
# linear._operands -- N-D matmul operands from actual dims/strides             #
# --------------------------------------------------------------------------- #
def test_operands_nd_input():
    ov = _make(LinearOverride)
    x = _FakeTensor((4, 8, 128), F16)  # [batch, M, K], stride (1024,128,1)
    w = _FakeTensor((256, 128), F16)  # [N, K], stride (128, 1)
    a_dims, a_str, b_dims, b_str, c_dims, rank1 = ov._operands(x, w, 256, 128)
    assert a_dims == [4, 8, 128] and a_str == [1024, 128, 1]
    # B: logical [1, K, N] with batch stride 0 and the transposed weight strides.
    assert b_dims == [1, 128, 256] and b_str == [0, 1, 128]
    assert c_dims == [4, 8, 256]
    assert rank1 is False


def test_operands_rank1_input_gets_unit_view():
    ov = _make(LinearOverride)
    x = _FakeTensor((128,), F16)  # [K]
    w = _FakeTensor((256, 128), F16)
    a_dims, a_str, b_dims, b_str, c_dims, rank1 = ov._operands(x, w, 256, 128)
    assert a_dims == [1, 128] and a_str == [0, 1]  # free [1,K] view
    assert b_dims == [128, 256] and b_str == [1, 128]
    assert c_dims == [1, 256]
    assert rank1 is True


# --------------------------------------------------------------------------- #
# Activation _mode maps (SiLU / GELU tanh vs erf)                             #
# --------------------------------------------------------------------------- #
def test_gelu_mode_tanh_vs_erf():
    ov = _make(GeluOverride)
    tanh_mode = object()
    erf_mode = object()
    ov.state.hipdnn = SimpleNamespace(
        PointwiseMode=SimpleNamespace(GELU_APPROX_TANH_FWD=tanh_mode, GELU_FWD=erf_mode)
    )
    assert ov._mode(approximate="tanh") is tanh_mode
    # exact erf gelu -> GELU_FWD (built into the graph; hipDNN decides support).
    assert ov._mode(approximate="none") is erf_mode


def test_silu_mode():
    ov = _make(SiluOverride)
    swish = object()
    ov.state.hipdnn = SimpleNamespace(PointwiseMode=SimpleNamespace(SWISH_FWD=swish))
    assert ov._mode() is swish


# --------------------------------------------------------------------------- #
# bootstrap._torch_backend_path -- find torch's bundled hipDNN backend        #
# --------------------------------------------------------------------------- #
def _fake_site(tmp_path, sdk_dir):
    """A site-packages holding torch and, if given, an SDK dir with the backend."""
    (tmp_path / "torch").mkdir()
    (tmp_path / "torch" / "__init__.py").touch()
    if sdk_dir:
        lib = tmp_path / sdk_dir / "lib"
        lib.mkdir(parents=True)
        (lib / "libhipdnn_backend.so").touch()
    return SimpleNamespace(__file__=str(tmp_path / "torch" / "__init__.py"))


@pytest.mark.parametrize(
    "sdk_dir", ["_rocm_sdk_libraries", "_rocm_sdk_libraries_gfx1151"]
)
def test_torch_backend_found_in_either_sdk_wheel_layout(tmp_path, monkeypatch, sdk_dir):
    monkeypatch.delenv("HIPDNN_TORCH_BACKEND_GLOB", raising=False)
    torch = _fake_site(tmp_path, sdk_dir)
    found = _torch_backend_path(torch)
    assert found == str(tmp_path / sdk_dir / "lib" / "libhipdnn_backend.so")


def test_torch_backend_missing_raises_naming_both_layouts(tmp_path, monkeypatch):
    monkeypatch.delenv("HIPDNN_TORCH_BACKEND_GLOB", raising=False)
    torch = _fake_site(tmp_path, None)
    with pytest.raises(BootstrapError) as excinfo:
        _torch_backend_path(torch)
    message = str(excinfo.value)
    for sdk_dir in ("_rocm_sdk_libraries", "_rocm_sdk_libraries_*"):
        expected = os.path.join(str(tmp_path), sdk_dir, "lib", "libhipdnn_backend.so")
        assert repr(expected) in message


def test_torch_backend_override_wins(tmp_path, monkeypatch):
    torch = _fake_site(tmp_path, "_rocm_sdk_libraries")
    other = tmp_path / "custom" / "libhipdnn_backend.so"
    other.parent.mkdir()
    other.touch()
    monkeypatch.setenv("HIPDNN_TORCH_BACKEND_GLOB", str(other))
    assert _torch_backend_path(torch) == str(other)


# sdpa._output_layout -- O takes Q's dimension order                          #
# --------------------------------------------------------------------------- #
def _layout_strides(alloc_dims, inverse):
    """Strides of ``empty(alloc_dims).permute(inverse)``, without torch."""
    alloc_strides = _contig_strides(alloc_dims)
    return tuple(alloc_strides[i] for i in inverse)


def test_output_layout_contiguous_bhsd_query_stays_contiguous():
    q_shape = (2, 8, 128, 64)
    alloc_dims, inverse = _output_layout(q_shape, _contig_strides(q_shape), 64)
    assert alloc_dims == [2, 8, 128, 64]
    assert _layout_strides(alloc_dims, inverse) == (65536, 8192, 64, 1)


def test_output_layout_bshd_view_query_gives_bshd_output():
    # A dense [B,S,H,D] tensor viewed as [B,H,S,D] with transpose(1, 2).
    q_shape, q_stride = (2, 8, 128, 64), (65536, 64, 512, 1)
    alloc_dims, inverse = _output_layout(q_shape, q_stride, 64)
    assert alloc_dims == [2, 128, 8, 64]
    assert _layout_strides(alloc_dims, inverse) == q_stride


def test_output_layout_uses_value_head_dim():
    q_shape, q_stride = (2, 8, 128, 64), (65536, 64, 512, 1)
    alloc_dims, inverse = _output_layout(q_shape, q_stride, 128)
    assert alloc_dims == [2, 128, 8, 128]
    assert _layout_strides(alloc_dims, inverse) == (131072, 128, 1024, 1)


def test_output_layout_unit_batch_ties_keep_logical_order():
    # B=1 contiguous: B and H share a stride; the tie must not reorder them.
    q_shape = (1, 1, 128, 64)
    alloc_dims, inverse = _output_layout(q_shape, _contig_strides(q_shape), 64)
    assert alloc_dims == [1, 1, 128, 64]
    assert inverse == [0, 1, 2, 3]


def test_output_layout_packed_qkv_slice_gives_dense_bshd_output():
    # Q sliced out of a [B,S,3,H,D] buffer: gaps between rows, same BSHD order.
    q_shape, q_stride = (2, 8, 128, 64), (196608, 64, 1536, 1)
    alloc_dims, inverse = _output_layout(q_shape, q_stride, 64)
    assert alloc_dims == [2, 128, 8, 64]
    assert _layout_strides(alloc_dims, inverse) == (65536, 64, 512, 1)


def test_output_layout_overlapping_query_falls_back_to_contiguous():
    # Heads broadcast with expand(): stride 0 on a non-unit dim, no order to copy.
    q_shape, q_stride = (2, 8, 128, 64), (8192, 0, 64, 1)
    alloc_dims, inverse = _output_layout(q_shape, q_stride, 64)
    assert alloc_dims == [2, 8, 128, 64]
    assert inverse == [0, 1, 2, 3]
